import hashlib
import numpy as np

TOPICS = {
    "Arus lalu lintas":   {"node": "Simpang", "unit": "kend/menit"},
    "Arus air/minyak":    {"node": "Simpul",  "unit": "L/s"},
    "Rangkaian listrik":  {"node": "Titik",   "unit": "A"},
}


def make_case(group_id, topic, n):
    """Jaringan dan b yang unik dan tetap untuk setiap kelompok, topik, dan ukuran."""
    key = f"{topic}|{group_id}|{n}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    rng = np.random.default_rng(seed)

    # pohon rentang (n−1 ruas) + 1 ruas tambahan = n ruas, sehingga matriks n × n
    edges = [(int(rng.integers(0, k)), k) for k in range(1, n)]
    u, v = rng.choice(n, size=2, replace=False)
    edges.append((int(u), int(v)))
    edges = [(a, c) if rng.random() < 0.5 else (c, a) for a, c in edges]

    # b dibuat berjumlah nol agar konsisten; tugas 4 mengubah satu nilainya
    b = rng.integers(-20, 21, n - 1).astype(float)
    b = np.append(b, -b.sum())
    return edges, b
