"""Shared word-mixer feature layout for entity status, slot anchors, and phrase copy.

Blocks:
  0..31    multi-band cue context (shared with _context)
  32..43   prior / position decay
  44..49   class mix
  50..64   lexical backoff
  65..88   within-story recurrence / discourse
  89..95   skip evidence
  96..100  pooled name bucket
  101..110 spectral SVD + EM
  111..122 slot anchor class log-odds (one feature per anchor table)
  123..135 entity / repeat status interactions
  136..140 name-mass discourse interactions
  141..162 longest-suffix phrase copy
  163..166 contextual token odds
  167..187 discourse anchors
"""

from typing import NamedTuple

N_ANCHORS = 12
SLOT_DIM = N_ANCHORS
ENTITY_DIM = 13
NAME_DIM = 5
COPY_FEATURE_DIM = 22
ODDS_DIM = 4
# Prefix length, sentence/paragraph age, quote length, three boundary
# distances, punctuation, paragraph counts, pronoun and gender cues.
ANCHOR_NVALS = (9, 6, 5, 8, 6, 6, 6, 4, 4, 4, 8, 9)
CLASS_ANCHORS = 9
INDUCED_DIM = len(ANCHOR_NVALS) + CLASS_ANCHORS
GAP_DIM = 74
BYTE_DIM = 64

SLOT_START = 111
ENTITY_START = SLOT_START + SLOT_DIM
NAME_START = ENTITY_START + ENTITY_DIM
COPY_START = NAME_START + NAME_DIM
ODDS_START = COPY_START + COPY_FEATURE_DIM
INDUCED_START = ODDS_START + ODDS_DIM
WORD_DIM = INDUCED_START + INDUCED_DIM


class Slot(NamedTuple):
    """At a possible word boundary. The first twelve entries index class tables."""

    context: int
    age_bucket: int
    opener: int
    previous_opener: int
    second: int
    last_previous: int
    after_comma: int
    first_quoted: int
    paragraph: int
    follower_class: int
    sentence_bucket: int
    name_bucket: int
    age: int
    awaiting: int
    quoted: int
    sentences_in_paragraph: int
    recent_count: int
    follower: int
    sentence: int


# Anchor value-space sizes that do not depend on the number of word classes.
# The eight class-valued anchors (indices 2..9) all use slot_classes + 5 values.
ANCHOR_FIXED = (4, 6, None, None, None, None, None, None, None, None, 32, 5)
NAME_CONTEXTS = 12  # (awaiting, quoted, sentence-age bucket)
NAME_STATUSES = 6   # rank(0,1,2+) x hero(0/1)
