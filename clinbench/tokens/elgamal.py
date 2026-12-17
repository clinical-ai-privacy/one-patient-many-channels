"""Threshold ElGamal with Chaum-Pedersen (DLEQ) proofs, and a plaintext-equality test.

    keygen:    sk in Z_q, pk = g^sk;  sk shared t-of-n (Shamir) with Feldman commitments
    encrypt:   (c1, c2) = (g^r, m * pk^r)                   -- m is a group element
    rerandom:  (c1 * g^r', c2 * pk^r')                      -- same plaintext, unlinkable
    partial:   d_i = c1^{s_i}  with DLEQ proof  log_g(h_i) = log_{c1}(d_i),  h_i = g^{s_i}
    combine:   c1^sk = prod d_i^{lambda_i}  (Lagrange at 0 over the quorum);  m = c2 / c1^sk
    PET:       D = (c1/c1', c2/c2') encrypts m/m'; each custodian blinds D by a random
               exponent with a DLEQ proof; a threshold decryption of the product is 1
               iff m = m' and a uniformly random element otherwise.

Security of the pieces is standard: IND-CPA under DDH (unlinkability), soundness of
DLEQ (no framing), and no opening without t shares (by construction against fewer than t
colluding custodians).
"""
from __future__ import annotations

from dataclasses import dataclass

from . import group as Gp
from .group import G, P, Q, exp, hash_to_scalar, inv, mul, rand_scalar


@dataclass(frozen=True)
class Ciphertext:
    c1: int
    c2: int

    def rerandomized(self, pk: int) -> Ciphertext:
        r = rand_scalar()
        return Ciphertext(mul(self.c1, exp(G, r)), mul(self.c2, exp(pk, r)))

    def quotient(self, other: Ciphertext) -> Ciphertext:
        return Ciphertext(mul(self.c1, inv(other.c1)), mul(self.c2, inv(other.c2)))

    def to_bytes(self) -> bytes:
        return Gp.element_bytes(self.c1) + Gp.element_bytes(self.c2)


@dataclass(frozen=True)
class DLEQProof:
    """Proof that log_{g1}(y1) = log_{g2}(y2)."""
    c: int
    z: int


def dleq_prove(g1: int, y1: int, g2: int, y2: int, x: int) -> DLEQProof:
    w = rand_scalar()
    a1, a2 = exp(g1, w), exp(g2, w)
    c = hash_to_scalar(g1, y1, g2, y2, a1, a2)
    return DLEQProof(c=c, z=(w + c * x) % Q)


def dleq_verify(g1: int, y1: int, g2: int, y2: int, pr: DLEQProof) -> bool:
    if not all(1 < v < P for v in (g1, y1, g2, y2)):
        return False
    a1 = mul(exp(g1, pr.z), inv(exp(y1, pr.c)))
    a2 = mul(exp(g2, pr.z), inv(exp(y2, pr.c)))
    return hash_to_scalar(g1, y1, g2, y2, a1, a2) == pr.c


def encrypt(pk: int, m: int) -> Ciphertext:
    r = rand_scalar()
    return Ciphertext(exp(G, r), mul(m, exp(pk, r)))


@dataclass(frozen=True)
class Share:
    index: int           # 1..n
    value: int           # s_i = f(index) in Z_q

    @property
    def public(self) -> int:
        return exp(G, self.value)


@dataclass(frozen=True)
class ThresholdKey:
    pk: int
    n: int
    t: int
    commitments: tuple[int, ...]       # Feldman: g^{a_0}, ..., g^{a_{t-1}}

    def verify_share(self, sh: Share) -> bool:
        lhs = sh.public
        rhs = 1
        for j, C in enumerate(self.commitments):
            rhs = mul(rhs, exp(C, pow(sh.index, j, Q)))
        return lhs == rhs


def keygen_threshold(n: int, t: int) -> tuple[ThresholdKey, list[Share]]:
    """A dealer-based t-of-n key (Feldman VSS). A Pedersen DKG removes the dealer; the
    shares, proofs and reconstruction below are unchanged by that choice."""
    if not (1 <= t <= n):
        raise ValueError("need 1 <= t <= n")
    coeffs = [rand_scalar() for _ in range(t)]
    shares = [Share(i, sum(a * pow(i, j, Q) for j, a in enumerate(coeffs)) % Q) for i in range(1, n + 1)]
    key = ThresholdKey(pk=exp(G, coeffs[0]), n=n, t=t, commitments=tuple(exp(G, a) for a in coeffs))
    return key, shares


def lagrange_at_zero(indices: list[int]) -> dict[int, int]:
    out = {}
    for i in indices:
        num, den = 1, 1
        for j in indices:
            if j != i:
                num = (num * (-j)) % Q
                den = (den * (i - j)) % Q
        out[i] = (num * pow(den, Q - 2, Q)) % Q
    return out


@dataclass(frozen=True)
class PartialDecryption:
    index: int
    d: int
    proof: DLEQProof


def partial_decrypt(sh: Share, ct: Ciphertext) -> PartialDecryption:
    d = exp(ct.c1, sh.value)
    return PartialDecryption(sh.index, d, dleq_prove(G, sh.public, ct.c1, d, sh.value))


def verify_partial(key: ThresholdKey, share_public: int, ct: Ciphertext, pd: PartialDecryption) -> bool:
    return dleq_verify(G, share_public, ct.c1, pd.d, pd.proof)


def combine(key: ThresholdKey, ct: Ciphertext, partials: list[PartialDecryption]) -> int:
    """Plaintext from >= t verified partial decryptions (verification is the caller's job)."""
    if len(partials) < key.t:
        raise ValueError(f"need {key.t} partial decryptions, got {len(partials)}")
    use = partials[: key.t]
    lam = lagrange_at_zero([p.index for p in use])
    s = 1
    for p in use:
        s = mul(s, exp(p.d, lam[p.index]))
    return mul(ct.c2, inv(s))


@dataclass(frozen=True)
class Blinding:
    index: int
    ct: Ciphertext           # (D1^r, D2^r)
    proof: DLEQProof         # log_{D1}(D1^r) = log_{D2}(D2^r)


def blind(index: int, D: Ciphertext) -> Blinding:
    r = rand_scalar()
    b = Ciphertext(exp(D.c1, r), exp(D.c2, r))
    return Blinding(index, b, dleq_prove(D.c1, b.c1, D.c2, b.c2, r))


def verify_blinding(D: Ciphertext, b: Blinding) -> bool:
    return dleq_verify(D.c1, b.ct.c1, D.c2, b.ct.c2, b.proof)


def combine_blindings(bs: list[Blinding]) -> Ciphertext:
    c1 = c2 = 1
    for b in bs:
        c1, c2 = mul(c1, b.ct.c1), mul(c2, b.ct.c2)
    return Ciphertext(c1, c2)
