#!/usr/bin/env python3
"""
MTG Card Scanner  -  webcam + OCR + Scryfall prices + JSON collection + curses UI

Setup (macOS):
    brew install tesseract
    pip install opencv-python pytesseract requests numpy

Run:
    python3 mtg_scanner.py

Your terminal app (Terminal / iTerm) needs Camera permission:
    System Settings > Privacy & Security > Camera
"""
import os
os.environ.setdefault("ESCDELAY", "25")  # make ESC responsive in curses

import csv
import curses
import json
import re
import time
import urllib.parse
import webbrowser
from datetime import datetime

import cv2
import numpy as np
import pytesseract
import requests

# ----------------------------------------------------------------- settings
DATA_FILE = os.path.expanduser("~/mtg_collection.json")
CSV_FILE = os.path.expanduser("~/mtg_collection.csv")
CAMERA_INDEX = 0          # try 1 if you get your iPhone (Continuity Camera)
CARD_W, CARD_H = 488, 680  # normalized card size after perspective warp

# Rough eBay fee estimate for trading cards (US). Verify current rates:
EBAY_FEE_PCT = 0.1325
EBAY_FEE_FLAT = 0.30

CONDITIONS = ["NM", "LP", "MP", "HP", "DMG"]
HEADERS = {"User-Agent": "MTGScanner/1.0", "Accept": "application/json"}
API = "https://api.scryfall.com"


# ------------------------------------------------------------ scryfall API
def _get(url, params=None):
    time.sleep(0.1)  # Scryfall asks for 50-100ms between requests
    try:
        r = requests.get(url, params=params, headers=HEADERS, timeout=10)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    return None


def lookup_fuzzy(name):
    return _get(f"{API}/cards/named", {"fuzzy": name})


def get_printings(card):
    """All printings of a card, newest first."""
    data = _get(card["prints_search_uri"])
    prints = data["data"] if data else [card]
    prints.sort(key=lambda c: c.get("released_at", ""), reverse=True)
    return prints


def refresh_prices(entries):
    """Batch-update prices for entries using /cards/collection."""
    ids = list({e["id"] for e in entries})
    updated = {}
    for i in range(0, len(ids), 75):
        chunk = ids[i:i + 75]
        time.sleep(0.1)
        try:
            r = requests.post(
                f"{API}/cards/collection",
                json={"identifiers": [{"id": x} for x in chunk]},
                headers=HEADERS, timeout=15)
            if r.status_code == 200:
                for c in r.json().get("data", []):
                    updated[c["id"]] = c.get("prices", {})
        except requests.RequestException:
            pass
    n = 0
    for e in entries:
        if e["id"] in updated:
            e["prices"] = updated[e["id"]]
            e["price_updated"] = datetime.now().isoformat(timespec="seconds")
            n += 1
    return n


# ---------------------------------------------------------- image / OCR
def order_points(pts):
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")


def find_card(frame):
    """Return 4 corner points of the biggest card-like quadrilateral."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    best, best_area = None, 0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 0.08 * w * h:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and area > best_area:
            best, best_area = approx, area
    return None if best is None else best.reshape(4, 2).astype("float32")


def warp_card(frame, quad):
    tl, tr, br, bl = order_points(quad)
    if np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl):  # landscape -> rotate
        tl, tr, br, bl = tr, br, bl, tl
    src = np.array([tl, tr, br, bl], dtype="float32")
    dst = np.array([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]], dtype="float32")
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame, m, (CARD_W, CARD_H))


def guide_rect(w, h):
    ch = int(h * 0.85)
    cw = int(ch * CARD_W / CARD_H)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return x0, y0, cw, ch


def guide_crop(frame):
    h, w = frame.shape[:2]
    x0, y0, cw, ch = guide_rect(w, h)
    return cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (CARD_W, CARD_H))


def name_candidates(card_img):
    """OCR the title strip, trying dark-on-light and light-on-dark."""
    strip = card_img[int(.035 * CARD_H):int(.105 * CARD_H),
                    int(.05 * CARD_W):int(.78 * CARD_W)]
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out = []
    for img in (th, cv2.bitwise_not(th)):
        try:
            t = pytesseract.image_to_string(img, config="--psm 7")
        except pytesseract.TesseractNotFoundError:
            raise RuntimeError("Tesseract not found. Run: brew install tesseract")
        t = re.sub(r"[^A-Za-z',\- ]", "", t).strip()
        if len(t) >= 3 and t not in out:
            out.append(t)
    return out


def scan_frame(frame):
    """Returns (scryfall_card, ocr_text) or (None, '')."""
    quad = find_card(frame)
    images = []
    if quad is not None:
        images.append(warp_card(frame, quad))
    images.append(guide_crop(frame))
    for img in images:
        for rot in (None, cv2.ROTATE_180):  # handle upside-down cards
            im = img if rot is None else cv2.rotate(img, rot)
            for text in name_candidates(im):
                card = lookup_fuzzy(text)
                if card:
                    return card, text
    return None, ""


# --------------------------------------------------------------- storage
def load_collection():
    try:
        with open(DATA_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_collection(items):
    tmp = DATA_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(items, f, indent=2)
    os.replace(tmp, DATA_FILE)


def price_of(prices, foil):
    p = (prices.get("usd_foil") or prices.get("usd_etched")) if foil else prices.get("usd")
    try:
        return float(p) if p else None
    except ValueError:
        return None


def entry_price(e):
    return price_of(e.get("prices", {}), e.get("foil", False))


def net_after_fees(p):
    return None if p is None else max(0.0, p * (1 - EBAY_FEE_PCT) - EBAY_FEE_FLAT)


def fmt(p):
    return "  —  " if p is None else f"${p:,.2f}"


def add_to_collection(items, card, foil, cond, qty):
    for e in items:
        if e["id"] == card["id"] and e["foil"] == foil and e["condition"] == cond:
            e["qty"] += qty
            e["prices"] = card.get("prices", {})
            e["price_updated"] = datetime.now().isoformat(timespec="seconds")
            save_collection(items)
            return
    items.append({
        "id": card["id"],
        "name": card["name"],
        "set": card["set"].upper(),
        "set_name": card["set_name"],
        "collector_number": card["collector_number"],
        "rarity": card.get("rarity", ""),
        "foil": foil,
        "condition": cond,
        "qty": qty,
        "prices": card.get("prices", {}),
        "scryfall_uri": card.get("scryfall_uri", ""),
        "added_at": datetime.now().isoformat(timespec="seconds"),
        "price_updated": datetime.now().isoformat(timespec="seconds"),
    })
    save_collection(items)


def ebay_sold_url(e):
    q = f'{e["name"]} {e["set_name"]} mtg'
    return ("https://www.ebay.com/sch/i.html?_nkw=" + urllib.parse.quote(q) +
            "&LH_Sold=1&LH_Complete=1&_sacat=183454")


def export_csv(items):
    with open(CSV_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Name", "Set", "Number", "Foil", "Condition", "Qty",
                    "Market", "Est Net (eBay)", "Suggested Title", "eBay Sold Search"])
        for e in items:
            p = entry_price(e)
            title = (f'MTG {e["name"]} {e["set_name"]} #{e["collector_number"]} '
                     f'{"Foil " if e["foil"] else ""}{e["condition"]}')
            w.writerow([e["name"], e["set"], e["collector_number"],
                        "Y" if e["foil"] else "N", e["condition"], e["qty"],
                        p if p is not None else "", 
                        round(net_after_fees(p), 2) if p is not None else "",
                        title, ebay_sold_url(e)])


# --------------------------------------------------------------- curses UI
def put(win, y, x, s, attr=0):
    h, w = win.getmaxyx()
    if y < 0 or y >= h or x >= w:
        return
    try:
        win.addstr(y, x, s[:max(0, w - x - 1)], attr)
    except curses.error:
        pass


def prompt(stdscr, label):
    h, w = stdscr.getmaxyx()
    stdscr.timeout(-1)
    curses.echo()
    curses.curs_set(1)
    put(stdscr, h - 2, 0, " " * (w - 1))
    put(stdscr, h - 2, 0, label, curses.A_BOLD)
    stdscr.refresh()
    try:
        s = stdscr.getstr(h - 2, len(label), 60).decode().strip()
    except Exception:
        s = ""
    curses.noecho()
    curses.curs_set(0)
    stdscr.timeout(30)
    return s


class App:
    def __init__(self, stdscr):
        self.scr = stdscr
        self.items = load_collection()
        self.mode = "scan"      # scan | confirm | collection
        self.msg = "Hold a card in the green box and press SPACE."
        # confirm state
        self.prints, self.pi = [], 0
        self.foil, self.cond, self.qty = False, "NM", 1
        # collection state
        self.sel, self.top, self.filter, self.sort = 0, 0, "", "price"
        self.confirm_delete = False

    # ---- helpers
    def view_items(self):
        its = [e for e in self.items if self.filter.lower() in e["name"].lower()]
        if self.sort == "price":
            its.sort(key=lambda e: (entry_price(e) or 0) * e["qty"], reverse=True)
        elif self.sort == "name":
            its.sort(key=lambda e: e["name"])
        else:
            its.sort(key=lambda e: e["added_at"], reverse=True)
        return its

    def total_value(self):
        return sum((entry_price(e) or 0) * e["qty"] for e in self.items)

    def do_scan(self, frame):
        self.msg = "Scanning..."
        self.draw()
        try:
            card, text = scan_frame(frame)
        except RuntimeError as ex:
            self.msg = str(ex)
            return
        if not card:
            self.msg = "Couldn't read the card. Try better light/angle, or press M to type the name."
            return
        self.start_confirm(card)

    def start_confirm(self, card):
        self.msg = "Loading printings..."
        self.draw()
        self.prints = get_printings(card)
        self.pi = next((i for i, c in enumerate(self.prints) if c["id"] == card["id"]), 0)
        self.foil, self.cond, self.qty = False, "NM", 1
        self.fix_foil()
        self.mode = "confirm"
        self.msg = ""

    def fix_foil(self):
        fin = self.prints[self.pi].get("finishes", [])
        if self.foil and "foil" not in fin and "etched" not in fin:
            self.foil = False
        if not self.foil and "nonfoil" not in fin and fin:
            self.foil = True

    # ---- drawing
    def draw(self):
        s = self.scr
        s.erase()
        h, w = s.getmaxyx()
        put(s, 0, 0, f" MTG SCANNER   Collection: {sum(e['qty'] for e in self.items)} cards"
                     f"   Value: {fmt(self.total_value())} ", curses.A_REVERSE)
        if self.mode == "scan":
            self.draw_scan(h, w)
        elif self.mode == "confirm":
            self.draw_confirm(h, w)
        else:
            self.draw_collection(h, w)
        if self.msg:
            put(s, h - 1, 0, self.msg, curses.A_BOLD)
        s.refresh()

    def draw_scan(self, h, w):
        put(self.scr, 2, 2, "SCAN MODE", curses.A_BOLD)
        put(self.scr, 4, 2, "SPACE  scan card in camera window")
        put(self.scr, 5, 2, "M      type a card name manually")
        put(self.scr, 6, 2, "V      view collection")
        put(self.scr, 7, 2, "Q      quit")
        put(self.scr, 9, 2, "Tip: line the card up with the green box, good light, no glare.")

    def draw_confirm(self, h, w):
        c = self.prints[self.pi]
        p = price_of(c.get("prices", {}), self.foil)
        put(self.scr, 2, 2, c["name"], curses.A_BOLD)
        put(self.scr, 3, 2, f'{c["set_name"]} ({c["set"].upper()}) #{c["collector_number"]}  '
                            f'{c.get("rarity", "")}')
        put(self.scr, 4, 2, f'Printing {self.pi + 1}/{len(self.prints)}   (←/→ to change)')
        put(self.scr, 6, 2, f'Finish: {"FOIL" if self.foil else "Non-foil"}   (F)')
        put(self.scr, 7, 2, f'Condition: {self.cond}   (C)')
        put(self.scr, 8, 2, f'Quantity: {self.qty}   (↑/↓)')
        pr = c.get("prices", {})
        put(self.scr, 10, 2, f'Market price:      {fmt(p)}', curses.A_BOLD)
        put(self.scr, 11, 2, f'Est. eBay net:     {fmt(net_after_fees(p))}  (after fees, before shipping)')
        put(self.scr, 12, 2, f'Other finishes:    nonfoil {fmt(price_of(pr, False))}   '
                             f'foil {fmt(price_of(pr, True))}')
        put(self.scr, 14, 2, "ENTER save   O open eBay sold listings   ESC/N discard")

    def draw_collection(self, h, w):
        its = self.view_items()
        put(self.scr, 1, 2, f'Sort: {self.sort} (S)   Filter: "{self.filter}" (/)', curses.A_DIM)
        hdr = f'{"Qty":>3}  {"Name":<30} {"Set":<5} {"#":<5} {"Fin":<4} {"Cnd":<3} {"Each":>9} {"Total":>10}'
        put(self.scr, 2, 1, hdr, curses.A_UNDERLINE)
        rows = h - 6
        if self.sel >= len(its):
            self.sel = max(0, len(its) - 1)
        if self.sel < self.top:
            self.top = self.sel
        if self.sel >= self.top + rows:
            self.top = self.sel - rows + 1
        for i, e in enumerate(its[self.top:self.top + rows]):
            p = entry_price(e)
            tot = None if p is None else p * e["qty"]
            line = (f'{e["qty"]:>3}  {e["name"][:30]:<30} {e["set"]:<5} '
                    f'{e["collector_number"][:5]:<5} {"FOIL" if e["foil"] else "":<4} '
                    f'{e["condition"]:<3} {fmt(p):>9} {fmt(tot):>10}')
            attr = curses.A_REVERSE if (self.top + i) == self.sel else 0
            put(self.scr, 3 + i, 1, line, attr)
        put(self.scr, h - 3, 1,
            "↑/↓ move  +/- qty  D delete  E eBay sold  O Scryfall  R refresh prices  X export CSV  B back")
        if self.confirm_delete:
            put(self.scr, h - 2, 1, "Delete this entry? (y/n)", curses.A_BOLD)

    # ---- input
    def handle(self, key, frame):
        if self.mode == "scan":
            if key in (ord(" "),):
                if frame is None:
                    self.msg = "No camera frame."
                else:
                    self.do_scan(frame)
            elif key in (ord("m"), ord("M")):
                name = prompt(self.scr, "Card name: ")
                if name:
                    card = lookup_fuzzy(name)
                    if card:
                        self.start_confirm(card)
                    else:
                        self.msg = f'No match for "{name}".'
            elif key in (ord("v"), ord("V")):
                self.mode, self.msg = "collection", ""
            elif key in (ord("q"), ord("Q")):
                return False
        elif self.mode == "confirm":
            c = self.prints[self.pi]
            if key == curses.KEY_RIGHT:
                self.pi = (self.pi + 1) % len(self.prints)
                self.fix_foil()
            elif key == curses.KEY_LEFT:
                self.pi = (self.pi - 1) % len(self.prints)
                self.fix_foil()
            elif key in (ord("f"), ord("F")):
                self.foil = not self.foil
            elif key in (ord("c"), ord("C")):
                self.cond = CONDITIONS[(CONDITIONS.index(self.cond) + 1) % len(CONDITIONS)]
            elif key == curses.KEY_UP:
                self.qty += 1
            elif key == curses.KEY_DOWN:
                self.qty = max(1, self.qty - 1)
            elif key in (ord("o"), ord("O")):
                webbrowser.open(ebay_sold_url({"name": c["name"], "set_name": c["set_name"]}))
            elif key in (10, 13, curses.KEY_ENTER):
                add_to_collection(self.items, c, self.foil, self.cond, self.qty)
                self.msg = f'Saved {self.qty}x {c["name"]} ({c["set"].upper()}). Next card!'
                self.mode = "scan"
            elif key in (27, ord("n"), ord("N")):
                self.mode, self.msg = "scan", "Discarded."
        else:  # collection
            its = self.view_items()
            if self.confirm_delete:
                if key in (ord("y"), ord("Y")) and its:
                    self.items.remove(its[self.sel])
                    save_collection(self.items)
                    self.msg = "Deleted."
                self.confirm_delete = False
                return True
            if key == curses.KEY_DOWN:
                self.sel = min(len(its) - 1, self.sel + 1)
            elif key == curses.KEY_UP:
                self.sel = max(0, self.sel - 1)
            elif key in (ord("+"), ord("=")) and its:
                its[self.sel]["qty"] += 1
                save_collection(self.items)
            elif key in (ord("-"), ord("_")) and its:
                its[self.sel]["qty"] = max(1, its[self.sel]["qty"] - 1)
                save_collection(self.items)
            elif key in (ord("d"), ord("D")) and its:
                self.confirm_delete = True
            elif key in (ord("e"), ord("E")) and its:
                webbrowser.open(ebay_sold_url(its[self.sel]))
            elif key in (ord("o"), ord("O")) and its and its[self.sel].get("scryfall_uri"):
                webbrowser.open(its[self.sel]["scryfall_uri"])
            elif key in (ord("r"), ord("R")):
                self.msg = "Refreshing prices..."
                self.draw()
                n = refresh_prices(self.items)
                save_collection(self.items)
                self.msg = f"Updated prices for {n} entries."
            elif key in (ord("s"), ord("S")):
                order = ["price", "name", "recent"]
                self.sort = order[(order.index(self.sort) + 1) % len(order)]
            elif key == ord("/"):
                self.filter = prompt(self.scr, "Filter by name: ")
                self.sel = self.top = 0
            elif key in (ord("x"), ord("X")):
                export_csv(self.items)
                self.msg = f"Exported to {CSV_FILE}"
            elif key in (ord("b"), ord("B"), 27):
                self.mode, self.msg = "scan", ""
        return True


# -------------------------------------------------------------------- main
def draw_preview(frame):
    disp = frame.copy()
    h, w = disp.shape[:2]
    x0, y0, cw, ch = guide_rect(w, h)
    cv2.rectangle(disp, (x0, y0), (x0 + cw, y0 + ch), (0, 255, 0), 2)
    quad = find_card(frame)
    if quad is not None:
        cv2.polylines(disp, [quad.astype(int)], True, (0, 200, 255), 2)
    cv2.imshow("MTG Scanner Camera", disp)
    cv2.waitKey(1)


def main(stdscr):
    curses.curs_set(0)
    stdscr.timeout(30)
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Could not open camera. Check Camera permission for your terminal.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    app = App(stdscr)
    frame = None
    try:
        while True:
            ok, f = cap.read()
            if ok:
                frame = f
                draw_preview(frame)
            app.draw()
            key = stdscr.getch()
            if key != -1 and app.handle(key, frame) is False:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    curses.wrapper(main)
