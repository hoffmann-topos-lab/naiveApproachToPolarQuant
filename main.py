from __future__ import annotations
import numpy as np

from formatting import format_bytes, print_compression_report, print_reconstruction_report
from polar_quant import PolarQuantVectorCodec


# Script de demonstração: gera um vetor aleatório, comprime e descomprime com o
# PolarQuantVectorCodec e imprime relatórios de compressão e de erro de reconstrução.
if __name__ == "__main__":
    dim = 32768
    bits_level0 = 8
    bits_other = 4
    seed = 123

    rng = np.random.default_rng(42)
    x = rng.standard_normal(dim).astype(np.float32)

    codec = PolarQuantVectorCodec(
        dim=dim,
        bits_level0=bits_level0,
        bits_other=bits_other,
        seed=seed,
        grid_size=4097,
    )

    print("=== CONFIGURAÇÃO ===")
    print(f"Dimensão do vetor   : {dim}")
    print(f"Bits nível 0        : {bits_level0}")
    print(f"Bits demais níveis  : {bits_other}")
    print(f"Seed                : {seed}")
    print()

    q = codec.compress(x)
    blob = codec.serialize(q)

    original_bytes = x.nbytes
    compressed_bytes = len(blob)

    print_compression_report(original_bytes, compressed_bytes)

    print("=== PAYLOAD ===")
    print(f"Bits teóricos       : {codec.theoretical_payload_bits()}")
    print(f"Bits payload real   : {q.payload_bits}")
    print(f"Bytes payload real  : {len(q.payload)} bytes ({format_bytes(len(q.payload))})")
    print(f"Bytes blob final    : {len(blob)} bytes ({format_bytes(len(blob))})")
    print()

    q2 = PolarQuantVectorCodec.deserialize(blob)
    codec2 = PolarQuantVectorCodec(
        dim=q2.dim,
        bits_level0=q2.bits_level0,
        bits_other=q2.bits_other,
        seed=q2.seed,
        grid_size=4097,
    )

    x_hat = codec2.decompress(q2)

    print_reconstruction_report(x, x_hat)

    print("=== AMOSTRA ===")
    print("x[:8]      =", np.array2string(x[:8], precision=6, suppress_small=False))
    print("x_hat[:8]  =", np.array2string(x_hat[:8], precision=6, suppress_small=False))
