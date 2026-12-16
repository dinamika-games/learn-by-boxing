"""Make the Anki packages (.apkg) of the tests of the import, with Anki's own library, in the
format of before 2.1.50 ("legacy": collection.anki21, media as JSON) and in the new one
(collection.anki21b, compressed with zstd, the media list as protobuf):

    python3 -m venv /tmp/anki-venv && /tmp/anki-venv/bin/pip install anki
    /tmp/anki-venv/bin/python test/data/anki/make.py test/data/anki

capitals-*.apkg is a deck which is imported: Basic notes, a reversed one, a picture, and cards
in every state of the default scheduler. Each of the others uses one feature which is not
covered, and is refused."""
import base64, pathlib, sys, tempfile, time
from anki.collection import Collection, ExportAnkiPackageOptions, DeckIdLimit
from anki.consts import *

out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")

def collection():
    d = tempfile.mkdtemp()
    return Collection(f"{d}/collection.anki2")

def basic(col, deck, front, back, model="Basic"):
    m = col.models.by_name(model)
    n = col.new_note(m)
    n.fields[0] = front
    if len(n.fields) > 1: n.fields[1] = back
    col.add_note(n, deck)
    return n

def export(col, did, name):
    for legacy in (True, False):
        p = out / f"{name}-{'legacy' if legacy else 'new'}.apkg"
        col.export_anki_package(out_path=str(p), options=ExportAnkiPackageOptions(with_scheduling=True, with_deck_configs=True, with_media=True, legacy=legacy), limit=DeckIdLimit(did))
        print("wrote", p, p.stat().st_size)

# the good one: basic notes, reversed ones, an image, some progress
col = collection()
did = col.decks.id("Capitals")
for i, (f, b) in enumerate([("France", "Paris"), ("Spain", "<b>Madrid</b>"), ("Italy", "Rome"), ("Japan", "Tokyo"), ("Peru", "Lima")]):
    basic(col, did, f, b)
col.media.write_data("dot.png", PNG)
basic(col, did, 'The dot <img src="dot.png">', "a dot")
basic(col, did, "chien", "dog", "Basic (and reversed card)")
cids = col.find_cards(f"did:{did}")
today = col.sched.today
now = int(time.time())
cards = [col.get_card(c) for c in sorted(cids)]
# France: review, due in 3 days, interval 10, ease 2300
c = cards[0]; c.type = CARD_TYPE_REV; c.queue = QUEUE_TYPE_REV; c.ivl = 10; c.due = today + 3; c.factor = 2300; c.reps = 5; c.lapses = 1; col.update_card(c)
# Spain: review, overdue by 2 days
c = cards[1]; c.type = CARD_TYPE_REV; c.queue = QUEUE_TYPE_REV; c.ivl = 4; c.due = today - 2; c.factor = 2500; c.reps = 3; col.update_card(c)
# Italy: learning, one step left, due in 5 minutes
c = cards[2]; c.type = CARD_TYPE_LRN; c.queue = QUEUE_TYPE_LRN; c.due = now + 300; c.left = 1001; c.reps = 1; col.update_card(c)
# Japan: relearning, due now
c = cards[3]; c.type = CARD_TYPE_RELEARNING; c.queue = QUEUE_TYPE_LRN; c.due = now - 10; c.ivl = 1; c.left = 1001; c.factor = 2100; c.reps = 8; c.lapses = 2; col.update_card(c)
# Peru: buried (it is due again tomorrow), a review
c = cards[4]; c.type = CARD_TYPE_REV; c.queue = QUEUE_TYPE_SIBLING_BURIED; c.ivl = 2; c.due = today; c.factor = 2500; c.reps = 2; col.update_card(c)
export(col, did, "capitals")

# the ones to reject
def single(name, setup):
    col = collection(); did = col.decks.id(name)
    setup(col, did)
    export(col, did, name)

single("cloze", lambda col, did: basic(col, did, "{{c1::Paris}} is in France", "", "Cloze"))
single("typein", lambda col, did: basic(col, did, "France", "Paris", "Basic (type in the answer)"))
single("optional", lambda col, did: basic(col, did, "France", "Paris", "Basic (optional reversed card)"))
def sound(col, did):
    col.media.write_data("a.mp3", b"ID3")
    basic(col, did, "Listen [sound:a.mp3]", "a")
single("sound", sound)
single("latex", lambda col, did: basic(col, did, r"\(x^2\)", "square"))
def suspended(col, did):
    basic(col, did, "France", "Paris"); basic(col, did, "Spain", "Madrid")
    c = col.get_card(col.find_cards(f"did:{did}")[0]); c.queue = QUEUE_TYPE_SUSPENDED; col.update_card(c)
single("suspended", suspended)
def custom(col, did):
    m = col.models.by_name("Basic"); m["tmpls"][0]["qfmt"] = "<b>{{Front}}</b><script>alert(1)</script>"; col.models.update_dict(m)
    basic(col, did, "France", "Paris")
single("template", custom)
def fsrs(col, did):
    col.set_config("fsrs", True)
    basic(col, did, "France", "Paris")
    col.decks.select(did)
    card = col.sched.getCard()
    col.sched.answerCard(card, 3)
    print("fsrs data:", col.db.scalar("select data from cards where id = ?", card.id))
single("fsrs", fsrs)
def three(col, did):
    m = col.models.by_name("Basic"); mm = col.models.copy(m); mm["name"] = "Three"; col.models.add_field(mm, col.models.new_field("Extra")); col.models.update_dict(mm)
    n = basic(col, did, "France", "Paris", "Three"); n.fields[2] = "a note"; col.update_note(n)
single("fields", three)
def nested(col, did):
    sub = col.decks.id("nested::sub"); basic(col, sub, "France", "Paris")
    basic(col, did, "Spain", "Madrid")
single("nested", nested)
