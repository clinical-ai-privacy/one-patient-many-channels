"""The token vault, assembled from elgamal.py and audit.py.

  Issuer     (the clinic)      pseudonym P(s) = H(secret, s) as a group element; a token
                               for each released chunk is Enc_pk(P(s)) with fresh
                               randomness, so two tokens of one subject are unlinkable.
  Custodians (t of n)          hold shares of sk; roles: 'resolver', 'auditor',
                               'emergency'. Each partial decryption carries a proof.
  Resolver                     opens a token (-> pseudonym) or tests whether two tokens
                               belong to one subject (PET), with a quorum, writing the
                               request to the audit log BEFORE the shares are used.
  TextVault                    chunk text under a per-subject key; erasing a subject
                               destroys the key (verifiable) and deletes the rows.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from .audit import AuditLog
from .elgamal import (
    Blinding,
    Ciphertext,
    PartialDecryption,
    Share,
    ThresholdKey,
    blind,
    combine,
    combine_blindings,
    encrypt,
    keygen_threshold,
    partial_decrypt,
    verify_blinding,
    verify_partial,
)
from .group import G, Q, exp, hash_to_group, hash_to_scalar, mul


class QuorumError(RuntimeError):
    pass


class ProofError(RuntimeError):
    pass


class UnissuedTokenError(RuntimeError):
    """ElGamal is malleable: a product of tokens decrypts to a product of pseudonyms, so one
    logged opening of a crafted ciphertext would reveal several subjects. Custodians themselves
    therefore serve only tokens signed by the issuer, and only against a logged request."""


def token_digest(ct: Ciphertext) -> str:
    return hashlib.sha256(ct.to_bytes()).hexdigest()


def schnorr_sign(sk: int, digest: str) -> tuple[int, int]:
    k = secrets.randbelow(Q - 1) + 1
    c = hash_to_scalar(exp(G, k), digest)
    return c, (k + c * sk) % Q


def schnorr_verify(pk: int, digest: str, sig: tuple[int, int]) -> bool:
    c, z = sig
    return hash_to_scalar(mul(exp(G, z), exp(pk, (Q - c) % Q)), digest) == c


@dataclass
class TokenBook:
    """What custodians check: the issuer's signatures, and which tokens were revoked. Its
    contents are public, so a write to it gains nothing without the signing key."""
    issuer_pk: int = 0
    signatures: dict[str, tuple[int, int]] = field(default_factory=dict)
    revoked: set[str] = field(default_factory=set)

    def valid(self, ct: Ciphertext) -> bool:
        d = token_digest(ct)
        return d in self.signatures and d not in self.revoked and schnorr_verify(self.issuer_pk, d, self.signatures[d])


@dataclass
class Custodian:
    cid: str
    role: str
    share: Share
    book: TokenBook
    log: AuditLog
    honest: bool = True

    @property
    def public(self) -> int:
        return self.share.public

    def _request(self, seq: int, kind: str) -> dict[str, Any]:
        e = self.log.entries[seq] if 0 <= seq < len(self.log.entries) else {}
        if e.get("kind") != kind or e.get("status") != "requested" or self.cid not in [c for c, _ in e.get("quorum", [])]:
            raise UnissuedTokenError(f"no logged {kind} request {seq} for custodian {self.cid}")
        return e

    def partial(self, ct: Ciphertext, seq: int) -> PartialDecryption:
        """A partial decryption of an issued token, against a request already in the log."""
        e = self._request(seq, "open")
        if e.get("token_digest") != token_digest(ct) or not self.book.valid(ct):
            raise UnissuedTokenError("token does not match the request, or was not issued")
        return self._partial(ct)

    def partial_pet(self, a: Ciphertext, b: Ciphertext, bs: list[Blinding], seq: int) -> PartialDecryption:
        """A partial decryption of the blinded quotient of two issued tokens."""
        e = self._request(seq, "pet")
        if e.get("token_digests") != [token_digest(a), token_digest(b)] or not (self.book.valid(a) and self.book.valid(b)):
            raise UnissuedTokenError("tokens do not match the request, or were not issued")
        D = a.quotient(b)
        if len({x.index for x in bs}) != len(bs) or not all(verify_blinding(D, x) for x in bs):
            raise ProofError("invalid blinding set")
        return self._partial(combine_blindings(bs))

    def _partial(self, ct: Ciphertext) -> PartialDecryption:
        pd = partial_decrypt(self.share, ct)
        if not self.honest:                      # a corrupt custodian: wrong value, recycled proof
            return PartialDecryption(pd.index, mul(pd.d, G), pd.proof)
        return pd

    def blinding(self, D: Ciphertext) -> Blinding:
        return blind(self.share.index, D)


@dataclass
class Issuer:
    key: ThresholdKey
    book: TokenBook
    secret: bytes = field(default_factory=lambda: secrets.token_bytes(32))
    sign_key: int = field(default_factory=lambda: secrets.randbelow(Q - 1) + 1)
    _cache: dict[str, int] = field(default_factory=dict)
    owner: dict[str, str] = field(default_factory=dict)       # token digest -> subject

    def __post_init__(self) -> None:
        self.book.issuer_pk = exp(G, self.sign_key)

    def pseudonym(self, subject_id: str) -> int:
        if subject_id not in self._cache:
            self._cache[subject_id] = hash_to_group(hmac.new(self.secret, subject_id.encode("utf-8"), "sha256").hexdigest())
        return self._cache[subject_id]

    def _sign(self, ct: Ciphertext, subject_id: str) -> Ciphertext:
        d = token_digest(ct)
        self.book.signatures[d] = schnorr_sign(self.sign_key, d)
        self.owner[d] = subject_id
        return ct

    def issue(self, subject_id: str) -> Ciphertext:
        return self._sign(encrypt(self.key.pk, self.pseudonym(subject_id)), subject_id)

    def issue_many(self, subject_ids: list[str]) -> list[Ciphertext]:
        return [self.issue(s) for s in subject_ids]

    def rerandomize(self, ct: Ciphertext) -> Ciphertext:
        if not self.book.valid(ct):
            raise UnissuedTokenError("cannot re-randomize a token that was not issued")
        return self._sign(ct.rerandomized(self.key.pk), self.owner[token_digest(ct)])

    def revoke(self, subject_id: str) -> int:
        """Right to erasure: the subject's tokens no longer open."""
        ds = {d for d, s in self.owner.items() if s == subject_id}
        self.book.revoked |= ds
        return len(ds)


@dataclass
class Resolver:
    key: ThresholdKey
    custodians: list[Custodian]
    log: AuditLog
    book: TokenBook

    def _quorum(self, cids: list[str]) -> list[Custodian]:
        by = {c.cid: c for c in self.custodians}
        qs = [by[c] for c in dict.fromkeys(cids)]           # a custodian counts once
        if len(qs) < self.key.t:
            raise QuorumError(f"{len(qs)} custodians, threshold is {self.key.t}")
        return qs

    def open(self, token: Ciphertext, token_id: str, quorum: list[str], requester: str, purpose: str) -> int:
        """Pseudonym of a token, or ProofError naming the custodian whose partial failed.
        The request, bound to the ciphertext, is logged before any share is used."""
        qs = self._quorum(quorum)
        d = token_digest(token)
        if not self.book.valid(token):
            self.log.append("open_refused", requester, purpose, token_id=token_id, token_digest=d, output=None)
            raise UnissuedTokenError("token not issued, or revoked")
        req = self.log.append("open", requester, purpose, token_id=token_id, token_digest=d,
                              quorum=[(c.cid, c.role) for c in qs], status="requested")
        partials, bad = [], []
        for c in qs:
            pd = c.partial(token, req["seq"])
            if verify_partial(self.key, c.public, token, pd):
                partials.append(pd)
            else:
                bad.append(c.cid)
        if bad or len(partials) < self.key.t:
            self.log.append("open_result", requester, purpose, request=req["seq"], status="rejected", bad_custodians=bad, output=None)
            raise ProofError(f"invalid partial decryption from {bad}")
        m = combine(self.key, token, partials)
        self.log.append("open_result", requester, purpose, request=req["seq"], status="opened",
                        output=hashlib.sha256(m.to_bytes(256, "big")).hexdigest()[:16])
        return m

    def same_subject(self, a: Ciphertext, b: Ciphertext, ids: tuple[str, str], quorum: list[str],
                     requester: str, purpose: str) -> bool:
        """Plaintext-equality test: learns one bit, not the pseudonym."""
        qs = self._quorum(quorum)
        ds = [token_digest(a), token_digest(b)]
        if not (self.book.valid(a) and self.book.valid(b)):
            self.log.append("pet_refused", requester, purpose, token_ids=list(ids), token_digests=ds, output=None)
            raise UnissuedTokenError("token not issued, or revoked")
        req = self.log.append("pet", requester, purpose, token_ids=list(ids), token_digests=ds,
                              quorum=[(c.cid, c.role) for c in qs], status="requested")
        D = a.quotient(b)
        bs = [c.blinding(D) for c in qs]
        E = combine_blindings(bs)
        partials = []
        for c in qs:
            pd = c.partial_pet(a, b, bs, req["seq"])
            if not verify_partial(self.key, c.public, E, pd):
                self.log.append("pet_result", requester, purpose, request=req["seq"], status="rejected", output=None)
                raise ProofError(f"invalid partial decryption from {c.cid}")
            partials.append(pd)
        same = combine(self.key, E, partials) == 1
        self.log.append("pet_result", requester, purpose, request=req["seq"], status="answered", output=int(same))
        return same


def _keystream(key: bytes, nonce: bytes, n: int) -> bytes:
    out, ctr = bytearray(), 0
    while len(out) < n:
        out += hmac.new(key, nonce + ctr.to_bytes(8, "big"), "sha256").digest()
        ctr += 1
    return bytes(out[:n])


@dataclass
class TextVault:
    """Encrypt-then-MAC with an HMAC-SHA256 keystream (standard library only; the
    construction is a keyed PRF in counter mode, which is what a cipher is). Per-subject
    keys; erasing a subject destroys its key."""
    keys: dict[str, bytes] = field(default_factory=dict)
    blobs: dict[str, bytes] = field(default_factory=dict)
    erased: set[str] = field(default_factory=set)

    def _key(self, subject_id: str) -> bytes:
        if subject_id in self.erased:
            raise KeyError(f"subject {subject_id} erased")
        if subject_id not in self.keys:
            self.keys[subject_id] = secrets.token_bytes(32)
        return self.keys[subject_id]

    def put(self, rid: str, subject_id: str, text: str) -> None:
        k = self._key(subject_id)
        nonce = secrets.token_bytes(16)
        data = text.encode("utf-8")
        ct = bytes(a ^ b for a, b in zip(data, _keystream(k, nonce, len(data))))
        tag = hmac.new(k, nonce + ct, "sha256").digest()
        self.blobs[rid] = subject_id.encode("utf-8") + b"\x00" + nonce + tag + ct

    def get(self, rid: str) -> str:
        blob = self.blobs[rid]
        sid, rest = blob.split(b"\x00", 1)
        k = self._key(sid.decode("utf-8"))
        nonce, tag, ct = rest[:16], rest[16:48], rest[48:]
        if not hmac.compare_digest(tag, hmac.new(k, nonce + ct, "sha256").digest()):
            raise ValueError("tag mismatch")
        return bytes(a ^ b for a, b in zip(ct, _keystream(k, nonce, len(ct)))).decode("utf-8")

    def erase(self, subject_id: str, log: AuditLog | None = None, requester: str = "clinic") -> int:
        """Destroy the key and drop the rows; returns the number of rows dropped."""
        self.keys.pop(subject_id, None)
        self.erased.add(subject_id)
        gone = [rid for rid, b in self.blobs.items() if b.split(b"\x00", 1)[0] == subject_id.encode("utf-8")]
        for rid in gone:
            del self.blobs[rid]
        if log is not None:
            log.append("erase", requester, "right to erasure", subject=subject_id, rows=len(gone), output=None)
        return len(gone)

    def readable(self, subject_id: str) -> bool:
        return subject_id in self.keys and subject_id not in self.erased


def setup(n: int = 3, t: int = 2, roles: tuple[str, ...] = ("resolver", "auditor", "emergency")) -> tuple[Issuer, Resolver, list[Custodian]]:
    key, shares = keygen_threshold(n, t)
    assert all(key.verify_share(s) for s in shares)
    book, log = TokenBook(), AuditLog()
    cust = [Custodian(cid=f"c{i + 1}", role=roles[i % len(roles)], share=s, book=book, log=log) for i, s in enumerate(shares)]
    return Issuer(key, book), Resolver(key, cust, log, book), cust


def timed(fn, *a, **kw) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t0
