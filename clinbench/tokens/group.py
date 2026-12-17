"""A prime-order group for the token scheme: a Schnorr group, i.e. the subgroup of
order q (256-bit prime) of Z_p^* for a 2048-bit prime p = q*r + 1 (the DSA/FIPS 186
construction). Generated once with Miller-Rabin and fixed here; the tests re-check
primality of p and q and that g has order q.

Pure Python big integers with 256-bit exponents: a few ms per exponentiation, enough to
issue a token for every chunk of a benchmark corpus and to time openings. A deployment
would use an elliptic-curve group; nothing in the scheme depends on the choice.
"""
from __future__ import annotations

import hashlib
import secrets

P_HEX = (
    "8E768922504A8DCDCB3DF9DCB72FB6D1E63B0724224E337E4D01FD6B0F39911129ED842E73E18FAFF7118FD51123C786"
    "B2E68BFFD7FE5FD4502458DB0C15B53B6EBF36998DEF11F9CA1FDD579C4AC8297D5AD4932B6C043082938D5A3A69AC9D"
    "B75D11BACB1D093ACAF4D35E606EF6C0742E9E91FC9385CB1B1A1CD1A13911834451B8DABDC293D19B772E5430D7FF47"
    "197504C7D86FE59A9220D380E9A2A2316514B4835C6A43098937F12D6721AAAA0A418DC736FA64EEF619C086A2881FC5"
    "2BFE89A1BE030FC7C9A8F3061D47A9735893131A9C40256F9C02373B34164E4D7C9E014C1E02ECF095483C9D6945A19C"
    "0EF63F3987CF3A77601E637E3387369F"
)
Q_HEX = "8F46CB7C0152029FD88AC2525442EE605A34B8DCB247F64E34537DADA834986B"
P = int(P_HEX, 16)          # 2048-bit prime, P = Q * R + 1
Q = int(Q_HEX, 16)          # 256-bit prime order of the subgroup
G = pow(2, (P - 1) // Q, P)   # generator of the order-Q subgroup


def is_probable_prime(n: int, rounds: int = 32) -> bool:
    """Miller-Rabin; used by the tests to check the constants above."""
    if n < 2:
        return False
    for sp in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29):
        if n % sp == 0:
            return n == sp
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(rounds):
        a = secrets.randbelow(n - 3) + 2
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def rand_scalar() -> int:
    """Uniform in [1, q-1]."""
    return secrets.randbelow(Q - 1) + 1


def hash_to_scalar(*parts: int | bytes | str) -> int:
    h = hashlib.sha256()
    for x in parts:
        b = x if isinstance(x, bytes) else (x.to_bytes((x.bit_length() + 7) // 8 or 1, "big") if isinstance(x, int)
                                            else x.encode("utf-8"))
        h.update(len(b).to_bytes(4, "big"))
        h.update(b)
    return int.from_bytes(h.digest(), "big") % Q


def hash_to_group(*parts: int | bytes | str) -> int:
    """An element of the order-q subgroup derived from the inputs (square of a hash)."""
    x = int.from_bytes(hashlib.sha512(repr(parts).encode("utf-8")).digest(), "big") % P
    y = pow(x, (P - 1) // Q, P)         # project into the order-q subgroup
    return y if y != 1 else G


def inv(x: int) -> int:
    return pow(x, P - 2, P)


def mul(a: int, b: int) -> int:
    return (a * b) % P


def exp(base: int, e: int) -> int:
    return pow(base, e % Q, P)


def element_bytes(x: int) -> bytes:
    return x.to_bytes(256, "big")
