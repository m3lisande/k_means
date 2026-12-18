import argparse
import numpy as np
from mpi4py import MPI

# mpirun -np 4 python k_means.py --input Data/DATA_S1.txt -n 1000 -d 2 -k 4 --max-iter 50 --threshold 0.001
# python3 Data/PlotClustering.py Data/DATA_S1.txt

# Configuration par défaut (pas d'en-tête N, D dans le fichier)
DEFAULT_INPUT_PATH = "Data/DATA_S1.txt"
DEFAULT_N = 1000
DEFAULT_D = 2
DEFAULT_K = 4
DEFAULT_OUTPUT_LABELS = "Labels_DATA_S1.txt"
DEFAULT_OUTPUT_CENTROIDS = "FinalCentroids_DATA_S1.txt"


from dataclasses import dataclass
from mpi4py import MPI


@dataclass
class TimingStats:
    compute_s: float = 0.0
    comm_s: float = 0.0

    @property
    def total_processing_s(self) -> float:
        return self.compute_s + self.comm_s


def compute_counts(n_total: int, size: int) -> np.ndarray:
    """Répartit n_total lignes de façon quasi égale entre `size` rangs."""
    base, rem = divmod(n_total, size)
    return np.array(
        [base + (1 if r < rem else 0) for r in range(size)],
        dtype=np.int64,
    )


def ring_allreduce_sum(comm: MPI.Comm, local_arr: np.ndarray, mpi_dtype, timings: TimingStats | None = None) -> np.ndarray:
    """
    Réduction globale (SOMME) en anneau point-à-point avec MPI_Sendrecv.
    - Chaque rang envoie à (rank + 1) % size et reçoit de (rank - 1) % size.
    - Au plus 1 émission et 1 réception simultanées par nœud.
    - Coût de latence linéaire en P (size - 1 étapes).
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    total = np.array(local_arr, copy=True)
    if size == 1:
        return total

    relay = np.array(local_arr, copy=True)
    recv_buf = np.empty_like(relay)

    src = (rank - 1) % size
    dst = (rank + 1) % size

    for step in range(size - 1):
        t0 = MPI.Wtime()
        comm.Sendrecv(
            [relay, mpi_dtype],
            dest=dst,
            sendtag=100 + step,
            recvbuf=[recv_buf, mpi_dtype],
            source=src,
            recvtag=100 + step,
        )
        if timings is not None:
            timings.comm_s += MPI.Wtime() - t0
        total += recv_buf
        relay[:] = recv_buf

    return total


def chain_bcast_centroids(comm: MPI.Comm, centroids: np.ndarray) -> np.ndarray:
    """
    Diffusion initiale de C en chaîne/anneau (0 -> 1 -> ... -> P-1)
    avec Send / Recv point-à-point.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    if size == 1:
        return centroids

    if rank == 0:
        comm.Send([centroids, MPI.DOUBLE], dest=1, tag=50)
    elif rank < size - 1:
        comm.Recv([centroids, MPI.DOUBLE], source=rank - 1, tag=50)
        comm.Send([centroids, MPI.DOUBLE], dest=rank + 1, tag=50)
    else:
        comm.Recv([centroids, MPI.DOUBLE], source=rank - 1, tag=50)

    return centroids


def _parse_text_rows(lines: list[str], d_dim: int) -> np.ndarray:
    """Parse des lignes 'x1\\tx2' (ou séparées par espaces) en float64 (n, d_dim)."""
    rows = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        vals = [float(v) for v in s.split()]
        if len(vals) != d_dim:
            raise ValueError(f"Attendu {d_dim} colonnes, reçu {len(vals)} : {s!r}")
        rows.append(vals)
    if not rows:
        return np.empty((0, d_dim), dtype=np.float64)
    return np.ascontiguousarray(rows, dtype=np.float64)


def stream_read_input_txt(
    comm: MPI.Comm,
    path: str,
    n_total: int,
    d_dim: int,
    chunk_rows: int = 256,
):
    """
    Stratégie A (lecture texte sans en-tête) :
    - Le rang 0 lit N lignes de D colonnes par blocs (streaming).
    - Garde sa propre tranche X_0 et envoie sérialisé à r = 1 .. P-1.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    counts = compute_counts(n_total, size)
    n_local = int(counts[rank])
    X_local = np.empty((n_local, d_dim), dtype=np.float64)

    if rank == 0:
        with open(path, "r", encoding="utf-8") as f:
            # 1. Tranche locale du rang 0
            offset = 0
            while offset < n_local:
                take = min(chunk_rows, n_local - offset)
                batch = [f.readline() for _ in range(take)]
                block = _parse_text_rows(batch, d_dim)
                if block.shape[0] != take:
                    raise EOFError("Fichier d'entrée plus court que N.")
                X_local[offset : offset + take] = block
                offset += take

            # 2. Streaming sérialisé vers les rangs 1 .. size - 1
            for r in range(1, size):
                nr = int(counts[r])
                sent = 0
                while sent < nr:
                    take = min(chunk_rows, nr - sent)
                    batch = [f.readline() for _ in range(take)]
                    block = _parse_text_rows(batch, d_dim)
                    if block.shape[0] != take:
                        raise EOFError("Fichier d'entrée plus court que N.")
                    comm.Send([block.ravel(), MPI.DOUBLE], dest=r, tag=10)
                    sent += take
    else:
        offset = 0
        while offset < n_local:
            take = min(chunk_rows, n_local - offset)
            recv_buf = np.empty(take * d_dim, dtype=np.float64)
            comm.Recv([recv_buf, MPI.DOUBLE], source=0, tag=10)
            X_local[offset : offset + take] = recv_buf.reshape(take, d_dim)
            offset += take

    return X_local


def stream_write_labels_txt(
    comm: MPI.Comm,
    path: str,
    labels_local: np.ndarray,
    chunk_rows: int = 1024,
):
    """
    Stratégie A (écriture texte) :
    - Le rang 0 écrit L_0 ligne par ligne, puis reçoit sérialisé L_r par blocs.
    - Pas de Gatherv global de L sur le rang 0.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()
    n_local = labels_local.shape[0]

    if rank == 0:
        with open(path, "w", encoding="utf-8") as f:
            # 1. Étiquettes locales du rang 0
            for i in range(0, n_local, chunk_rows):
                block = labels_local[i : i + chunk_rows]
                f.write("".join(f"{int(lbl)}\n" for lbl in block))

            # 2. Réception sérialisée des autres rangs
            for r in range(1, size):
                nr = int(comm.recv(source=r, tag=20))
                received = 0
                while received < nr:
                    take = min(chunk_rows, nr - received)
                    buf = np.empty(take, dtype=np.int32)
                    comm.Recv([buf, MPI.INT], source=r, tag=21)
                    f.write("".join(f"{int(lbl)}\n" for lbl in buf))
                    received += take
    else:
        comm.send(n_local, dest=0, tag=20)
        for i in range(0, n_local, chunk_rows):
            block = np.ascontiguousarray(labels_local[i : i + chunk_rows], dtype=np.int32)
            comm.Send([block, MPI.INT], dest=0, tag=21)

def init_centroids(
    comm: MPI.Comm,
    X_local: np.ndarray,
    k: int,
    seed: int = 42,
) -> np.ndarray:
    """Initialisation sur rang 0 puis diffusion en chaîne/anneau."""
    rank = comm.Get_rank()
    d_dim = X_local.shape[1]
    centroids = np.empty((k, d_dim), dtype=np.float64)

    if rank == 0:
        rng = np.random.default_rng(seed)
        if X_local.shape[0] >= k:
            idx = rng.choice(X_local.shape[0], size=k, replace=False)
            centroids[:] = X_local[idx]
        else:
            centroids[:] = rng.normal(size=(k, d_dim))

    return chain_bcast_centroids(comm, centroids)

def write_centroids_txt(path: str, centroids: np.ndarray):
    """Écrit K centroïdes (un par ligne, coordonnées séparées par tabulation)."""
    with open(path, "w", encoding="utf-8") as f:
        for row in centroids:
            f.write("\t".join(f"{val:.6f}" for val in row) + "\n")

def kmeans_mpi_ring(
    comm: MPI.Comm,
    X_local: np.ndarray,
    n_total: int,
    k: int,
    max_iter: int,
    threshold: float,
    seed: int = 42,
):
    n_local, d_dim = X_local.shape
    labels_local = np.full(n_local, -1, dtype=np.int32)
    timings = TimingStats()
    centroids = init_centroids(comm, X_local, k=k, seed=seed)

    local_sum = np.empty((k, d_dim), dtype=np.float64)
    local_count = np.empty(k, dtype=np.int64)

    n_iters = 0
    change_rate = 1.0

    for it in range(max_iter):
        n_iters = it + 1

        # 1. Affectation locale
        t0 = MPI.Wtime()
        diff = X_local[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        new_labels = np.argmin(dist2, axis=1).astype(np.int32)

        local_changed = int(np.count_nonzero(new_labels != labels_local))
        labels_local = new_labels

        # 2. Accumulation locale
        local_sum.fill(0.0)
        local_count.fill(0)
        np.add.at(local_sum, labels_local, X_local)
        np.add.at(local_count, labels_local, 1)
        timings.compute_s += MPI.Wtime() - t0

        # 3. Réduction globale en anneau (Sendrecv)
        global_sum = ring_allreduce_sum(comm, local_sum, MPI.DOUBLE)
        global_count = ring_allreduce_sum(comm, local_count, MPI.INT64_T)

        # 4. Mise à jour locale des centroïdes
        t0 = MPI.Wtime()
        for c_idx in range(k):
            cnt = global_count[c_idx]
            if cnt > 0:
                centroids[c_idx] = global_sum[c_idx] / cnt
        timings.compute_s += MPI.Wtime() - t0

        # 5. Taux global de changement via anneau
        local_changed_arr = np.array([local_changed], dtype=np.int64)
        global_changed_arr = ring_allreduce_sum(comm, local_changed_arr, MPI.INT64_T)
        t0 = MPI.Wtime()
        change_rate = float(global_changed_arr[0]) / float(n_total)
        timings.compute_s += MPI.Wtime() - t0


        if comm.Get_rank() == 0:
            print(f"[iter {n_iters}] change_rate={change_rate:.6f}")

        if change_rate < threshold:
            break

    return labels_local, centroids, n_iters, change_rate


def main():
    parser = argparse.ArgumentParser(description="K-means MPI (mpi4py) - Ring + Stratégie A")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Chemin vers le fichier texte (ex: Data/DATA_S1.txt)")
    parser.add_argument("--output-labels", default=DEFAULT_OUTPUT_LABELS)
    parser.add_argument("--output-centroids", default=DEFAULT_OUTPUT_CENTROIDS)
    parser.add_argument("-n", "--n-total", type=int, default=DEFAULT_N)
    parser.add_argument("-d", "--dim", type=int, default=DEFAULT_D)
    parser.add_argument("-k", "--clusters", type=int, default=DEFAULT_K)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--threshold", type=float, default=1e-3)
    parser.add_argument("--chunk-rows", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    X_local = stream_read_input_txt(
        comm=comm,
        path=args.input,
        n_total=args.n_total,
        d_dim=args.dim,
        chunk_rows=args.chunk_rows,
    )

    labels_local, centroids, n_iters, change_rate = kmeans_mpi_ring(
        comm=comm,
        X_local=X_local,
        n_total=args.n_total,
        k=args.clusters,
        max_iter=args.max_iter,
        threshold=args.threshold,
        seed=args.seed,
        timings=timings,
    )

    local_metrics = np.array(
        [timings.compute_s, timings.comm_s, timings.total_processing_s],
        dtype=np.float64,
    )
    max_metrics = np.empty_like(local_metrics)
    comm.Reduce(local_metrics, max_metrics, op=MPI.MAX, root=0)

    if comm.Get_rank() == 0:
        compute_max, comm_max, total_max = max_metrics
        print(
            f"[timing max across ranks] compute={compute_max:.6f}s "
            f"comm={comm_max:.6f}s total_processing={total_max:.6f}s"
        )
        
    stream_write_labels_txt(comm, args.output_labels, labels_local, chunk_rows=args.chunk_rows)

    if comm.Get_rank() == 0:
        write_centroids_txt(args.output_centroids, centroids)
        print(f"Terminé en {n_iters} itérations (final change_rate={change_rate:.6f}).")

if __name__ == "__main__":
    main()
