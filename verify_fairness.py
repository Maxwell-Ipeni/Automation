"""
Provably-fair hash-chain verifier (educational/audit tool).

Crash games like Pakakumi publish a "final hash" before any betting starts.
Every later round's hash must satisfy:

    SHA256(round_hash) == hash_revealed_for_the_previous_round

Because SHA-256 is a one-way function, this lets you PROVE after the fact
that the operator didn't swap in a different hash once they saw how much
money was riding on a round. It does NOT let you, or anyone, predict the
hash for a round that hasn't happened yet -- that would require inverting
SHA-256, which nobody can do.

Use this to audit rounds you've already played, by pasting in the hashes
the platform discloses in its round history / "verify" page.
"""

import hashlib


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def verify_chain_link(revealed_hash: str, previous_hash: str) -> bool:
    """
    Confirms `revealed_hash` is the genuine predecessor of `previous_hash`
    in the chain, i.e. SHA256(revealed_hash) == previous_hash.
    """
    return sha256(revealed_hash) == previous_hash


def verify_full_chain(hash_list_newest_first: list[str]) -> bool:
    """
    Given a list of consecutively revealed round hashes (most recent first,
    as platforms typically display them), checks that each one correctly
    hashes forward into the next, all the way back to a known anchor.
    """
    for newer, older in zip(hash_list_newest_first, hash_list_newest_first[1:]):
        if not verify_chain_link(older, newer):
            return False
    return True


if __name__ == "__main__":
    # Toy example with a chain we generate ourselves, just to show the check works.
    secret_seed = "this_would_be_the_operator's_real_secret"
    chain = [secret_seed]
    for _ in range(5):
        chain.append(sha256(chain[-1]))
    # chain[-1] is the "final hash" that would be published in advance.
    # Rounds get revealed in reverse order: chain[-2], chain[-3], ... chain[0]

    revealed_so_far = list(reversed(chain))  # newest-first, as a platform would show you
    print("Revealed hashes (newest first):")
    for h in revealed_so_far:
        print(" ", h)

    print("\nChain verifies as untampered:", verify_full_chain(revealed_so_far))

    # Tamper with one hash to show detection working
    tampered = revealed_so_far.copy()
    tampered[2] = "0" * 64
    print("Tampered chain correctly flagged:", not verify_full_chain(tampered))
