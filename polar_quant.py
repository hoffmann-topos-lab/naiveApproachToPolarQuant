from __future__ import annotations
import math
import struct
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


MAGIC = b"PLRQ"


def is_power_of_two(n: int) -> bool:
    """Retorna True se n é potência de 2 positiva."""
    return n > 0 and (n & (n - 1)) == 0


class BitWriter:
    """Buffer de escrita bit-a-bit que acumula valores em bytes little-endian."""

    def __init__(self) -> None:
        """Inicializa o buffer vazio e os contadores internos de bits."""
        self._buf = bytearray()
        self._cur = 0
        self._nbits = 0

    def write(self, value: int, bits: int) -> None:
        """Escreve os `bits` menos significativos de `value` no fluxo."""
        while bits > 0:
            free = 8 - self._nbits
            take = min(free, bits)
            chunk = value & ((1 << take) - 1)
            self._cur |= chunk << self._nbits
            self._nbits += take
            value >>= take
            bits -= take

            if self._nbits == 8:
                self._buf.append(self._cur)
                self._cur = 0
                self._nbits = 0

    def finish(self) -> bytes:
        """Finaliza o fluxo, descarregando bits pendentes, e retorna os bytes acumulados."""
        if self._nbits > 0:
            self._buf.append(self._cur)
            self._cur = 0
            self._nbits = 0
        return bytes(self._buf)


class BitReader:
    """Leitor bit-a-bit de um buffer de bytes, complementar ao BitWriter."""

    def __init__(self, data: bytes) -> None:
        """Inicializa o leitor sobre `data` e zera os contadores internos."""
        self._data = data
        self._pos = 0
        self._cur = 0
        self._nbits = 0

    def read(self, bits: int) -> int:
        """Lê `bits` bits do fluxo e retorna o inteiro correspondente."""
        out = 0
        shift = 0

        while bits > 0:
            if self._nbits == 0:
                if self._pos >= len(self._data):
                    raise EOFError("Fim inesperado do fluxo de bits.")
                self._cur = self._data[self._pos]
                self._pos += 1
                self._nbits = 8

            take = min(bits, self._nbits)
            chunk = self._cur & ((1 << take) - 1)

            out |= chunk << shift

            self._cur >>= take
            self._nbits -= take
            bits -= take
            shift += take

        return out


def fwht_inplace(x: np.ndarray) -> None:
    """Aplica a Fast Walsh-Hadamard Transform in-place em um vetor de tamanho potência de 2."""
    n = x.shape[0]
    h = 1
    while h < n:
        step = h * 2
        for i in range(0, n, step):
            a = x[i:i + h].copy()
            b = x[i + h:i + step].copy()
            x[i:i + h] = a + b
            x[i + h:i + step] = a - b
        h = step


def hadamard_orthogonal(x: np.ndarray) -> np.ndarray:
    """Retorna a transformada de Hadamard normalizada (ortogonal) de `x`."""
    y = np.asarray(x, dtype=np.float32).copy()
    fwht_inplace(y)
    y /= math.sqrt(y.shape[0])
    return y


def make_signs(dim: int, seed: int) -> np.ndarray:
    """Gera um vetor determinístico de sinais aleatórios ±1 a partir de `seed`."""
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=dim, dtype=np.int8)
    return np.where(signs == 0, -1.0, 1.0).astype(np.float32)


def random_hadamard_rotate(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Aplica rotação Hadamard aleatorizada (sinais seguidos de Hadamard ortogonal)."""
    return hadamard_orthogonal(x * signs)


def inverse_random_hadamard_rotate(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Desfaz a rotação Hadamard aleatorizada, invertendo `random_hadamard_rotate`."""
    return hadamard_orthogonal(x) * signs


def polar_transform_recursive(x: np.ndarray) -> Tuple[List[np.ndarray], np.float32]:
    """Decompõe `x` recursivamente em ângulos por nível e um raio escalar no topo."""
    if x.ndim != 1:
        raise ValueError("x deve ser 1D.")
    if not is_power_of_two(x.shape[0]):
        raise ValueError("A dimensão deve ser potência de 2.")

    current = np.asarray(x, dtype=np.float32).copy()
    levels: List[np.ndarray] = []

    while current.shape[0] > 1:
        a = current[0::2]
        b = current[1::2]
        theta = np.arctan2(b, a).astype(np.float32)
        radii = np.hypot(a, b).astype(np.float32)
        levels.append(theta)
        current = radii

    return levels, np.float32(current[0])


def inverse_polar_transform_recursive(levels: List[np.ndarray], top_radius: float) -> np.ndarray:
    """Reconstrói o vetor original a partir dos ângulos por nível e do raio do topo."""
    current = np.array([top_radius], dtype=np.float32)

    for theta in reversed(levels):
        if theta.shape[0] != current.shape[0]:
            raise ValueError("Estrutura inconsistente de níveis.")

        c = np.cos(theta).astype(np.float32)
        s = np.sin(theta).astype(np.float32)

        a = (current * c).astype(np.float32)
        b = (current * s).astype(np.float32)

        out = np.empty(theta.shape[0] * 2, dtype=np.float32)
        out[0::2] = a
        out[1::2] = b
        current = out

    return current


def angle_pdf(level: int, theta: np.ndarray) -> np.ndarray:
    """Retorna a densidade teórica dos ângulos do nível `level` avaliada em `theta`."""
    x = np.asarray(theta, dtype=np.float64)

    if level == 0:
        return np.where((x >= -math.pi) & (x < math.pi), 1.0 / (2.0 * math.pi), 0.0)

    m = 2 ** (level - 1)

    out = np.zeros_like(x, dtype=np.float64)
    mask = (x >= 0.0) & (x <= math.pi / 2.0)
    if not np.any(mask):
        return out

    xx = x[mask]
    s = np.sin(xx)
    c = np.cos(xx)

    eps = 1e-300
    log_coeff = math.log(2.0) + math.lgamma(m) - 2.0 * math.lgamma(m / 2.0)
    log_pdf = log_coeff + (m - 1) * np.log(np.clip(s, eps, None)) + (m - 1) * np.log(np.clip(c, eps, None))

    out[mask] = np.exp(log_pdf)
    return out


def lloyd_max_codebook(
    level: int,
    bits: int,
    grid_size: int = 4097,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula centróides e fronteiras ótimas (Lloyd-Max) para quantizar ângulos de um nível."""
    if bits < 1:
        raise ValueError("bits deve ser >= 1")

    k = 1 << bits

    if level == 0:
        a, b = -math.pi, math.pi
        step = (b - a) / k
        centers = np.array([a + (i + 0.5) * step for i in range(k)], dtype=np.float32)
        boundaries = np.array([a + i * step for i in range(k + 1)], dtype=np.float32)
        return centers, boundaries

    a, b = 0.0, math.pi / 2.0
    xs = np.linspace(a, b, grid_size, dtype=np.float64)
    pdf = angle_pdf(level, xs)

    dx = float(xs[1] - xs[0])
    mass = float(np.sum(pdf) * dx)
    if mass <= 0.0 or not np.isfinite(mass):
        step = (b - a) / k
        centers = np.array([a + (i + 0.5) * step for i in range(k)], dtype=np.float32)
        boundaries = np.array([a + i * step for i in range(k + 1)], dtype=np.float32)
        return centers, boundaries

    pdf /= mass
    cdf = np.cumsum(pdf) * dx

    centers = np.empty(k, dtype=np.float64)
    for i in range(k):
        q = (i + 0.5) / k
        idx = min(int(np.searchsorted(cdf, q)), grid_size - 1)
        centers[i] = xs[idx]

    boundaries = np.empty(k + 1, dtype=np.float64)
    boundaries[0] = a
    boundaries[-1] = b

    for _ in range(max_iter):
        old = centers.copy()
        boundaries[1:-1] = 0.5 * (centers[:-1] + centers[1:])

        for j in range(k):
            left = boundaries[j]
            right = boundaries[j + 1]

            if j < k - 1:
                mask = (xs >= left) & (xs < right)
            else:
                mask = (xs >= left) & (xs <= right)

            xw = xs[mask]
            w = pdf[mask]
            mass_j = float(np.sum(w) * dx)

            if mass_j <= 1e-18 or not np.isfinite(mass_j):
                centers[j] = 0.5 * (left + right)
            else:
                centers[j] = float(np.sum(xw * w) * dx / mass_j)

        if float(np.max(np.abs(centers - old))) < tol:
            break

    boundaries[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    return centers.astype(np.float32), boundaries.astype(np.float32)


@dataclass
class Codebook:
    """Codebook escalar para um nível da árvore polar, com centróides e fronteiras."""

    level: int
    bits: int
    centroids: np.ndarray
    boundaries: np.ndarray

    def encode(self, theta: np.ndarray) -> np.ndarray:
        """Quantiza ângulos em índices inteiros usando as fronteiras do codebook."""
        x = np.asarray(theta, dtype=np.float32)

        if self.level > 0:
            x = np.clip(x, 0.0, math.pi / 2.0)

        idx = np.searchsorted(self.boundaries[1:-1], x, side="right")
        return idx.astype(np.uint16)

    def decode(self, idx: np.ndarray) -> np.ndarray:
        """Decodifica índices em ângulos aproximados usando os centróides."""
        return self.centroids[np.asarray(idx, dtype=np.int64)]


def build_codebooks(dim: int, bits_level0: int, bits_other: int, grid_size: int = 4097) -> List[Codebook]:
    """Constrói a lista de codebooks Lloyd-Max, um por nível da decomposição polar."""
    nlevels = int(math.log2(dim))
    books: List[Codebook] = []

    for level in range(nlevels):
        bits = bits_level0 if level == 0 else bits_other
        centroids, boundaries = lloyd_max_codebook(level, bits, grid_size=grid_size)
        books.append(Codebook(level=level, bits=bits, centroids=centroids, boundaries=boundaries))

    return books


@dataclass
class QuantizedVector:
    """Representação comprimida de um vetor: parâmetros, raio do topo e payload de bits."""

    dim: int
    bits_level0: int
    bits_other: int
    seed: int
    top_radius: np.float32
    payload_bits: int
    payload: bytes


class PolarQuantVectorCodec:
    """Codec que comprime e descomprime vetores via rotação Hadamard e quantização polar."""

    def __init__(
        self,
        dim: int,
        bits_level0: int = 8,
        bits_other: int = 4,
        seed: int = 123,
        grid_size: int = 4097,
    ) -> None:
        """Valida parâmetros e precomputa sinais e codebooks para a dimensão dada."""
        if not is_power_of_two(dim):
            raise ValueError("dim deve ser potência de 2.")
        if bits_level0 < 1 or bits_other < 1:
            raise ValueError("bits devem ser >= 1.")

        self.dim = dim
        self.bits_level0 = bits_level0
        self.bits_other = bits_other
        self.seed = seed
        self.signs = make_signs(dim, seed)
        self.codebooks = build_codebooks(dim, bits_level0, bits_other, grid_size=grid_size)

    def compress(self, x: np.ndarray) -> QuantizedVector:
        """Comprime o vetor `x` aplicando rotação, transformada polar e quantização por nível."""
        x = np.asarray(x, dtype=np.float32).ravel()
        if x.shape[0] != self.dim:
            raise ValueError(f"O vetor deve ter dimensão {self.dim}.")

        y = random_hadamard_rotate(x, self.signs)
        levels, top_radius = polar_transform_recursive(y)

        bw = BitWriter()
        payload_bits = 0

        for theta, book in zip(levels, self.codebooks):
            indices = book.encode(theta)
            for v in indices.tolist():
                bw.write(int(v), book.bits)
            payload_bits += int(indices.shape[0]) * book.bits

        payload = bw.finish()

        return QuantizedVector(
            dim=self.dim,
            bits_level0=self.bits_level0,
            bits_other=self.bits_other,
            seed=self.seed,
            top_radius=np.float32(top_radius),
            payload_bits=payload_bits,
            payload=payload,
        )

    def decompress(self, q: QuantizedVector) -> np.ndarray:
        """Reconstrói o vetor original a partir de uma `QuantizedVector`, validando os parâmetros."""
        if q.dim != self.dim:
            raise ValueError("Dimensão incompatível.")
        if q.bits_level0 != self.bits_level0 or q.bits_other != self.bits_other:
            raise ValueError("Configuração de bits incompatível.")
        if q.seed != self.seed:
            raise ValueError("Seed incompatível.")

        br = BitReader(q.payload)
        levels: List[np.ndarray] = []

        for level, book in enumerate(self.codebooks):
            size = self.dim >> (level + 1)
            idx = np.fromiter((br.read(book.bits) for _ in range(size)), dtype=np.uint16, count=size)
            levels.append(book.decode(idx))

        y_hat = inverse_polar_transform_recursive(levels, float(q.top_radius))
        x_hat = inverse_random_hadamard_rotate(y_hat, self.signs)
        return x_hat.astype(np.float32)

    def theoretical_payload_bits(self) -> int:
        """Calcula o número teórico de bits do payload dada a configuração atual do codec."""
        total = 0
        for level in range(int(math.log2(self.dim))):
            count = self.dim >> (level + 1)
            bits = self.bits_level0 if level == 0 else self.bits_other
            total += count * bits
        return total

    def serialize(self, q: QuantizedVector) -> bytes:
        """Serializa uma `QuantizedVector` em um blob binário com cabeçalho e payload."""
        header = bytearray()
        header += MAGIC
        header += struct.pack("<I", q.dim)
        header += struct.pack("<B", q.bits_level0)
        header += struct.pack("<B", q.bits_other)
        header += struct.pack("<Q", q.seed)
        header += struct.pack("<f", float(q.top_radius))
        header += struct.pack("<I", q.payload_bits)
        header += struct.pack("<I", len(q.payload))
        return bytes(header) + q.payload

    @staticmethod
    def deserialize(blob: bytes) -> QuantizedVector:
        """Lê um blob binário e reconstrói a `QuantizedVector` correspondente."""
        offset = 0

        if blob[offset:offset + 4] != MAGIC:
            raise ValueError("Magic inválida.")
        offset += 4

        dim = struct.unpack_from("<I", blob, offset)[0]
        offset += 4

        bits_level0 = struct.unpack_from("<B", blob, offset)[0]
        offset += 1

        bits_other = struct.unpack_from("<B", blob, offset)[0]
        offset += 1

        seed = struct.unpack_from("<Q", blob, offset)[0]
        offset += 8

        top_radius = struct.unpack_from("<f", blob, offset)[0]
        offset += 4

        payload_bits = struct.unpack_from("<I", blob, offset)[0]
        offset += 4

        payload_nbytes = struct.unpack_from("<I", blob, offset)[0]
        offset += 4

        payload = blob[offset:offset + payload_nbytes]
        if len(payload) != payload_nbytes:
            raise ValueError("Blob truncado.")

        return QuantizedVector(
            dim=dim,
            bits_level0=bits_level0,
            bits_other=bits_other,
            seed=seed,
            top_radius=np.float32(top_radius),
            payload_bits=payload_bits,
            payload=payload,
        )
