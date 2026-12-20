"""Print-ready reports from the same complete, read-only tracks used by the dashboard."""
from __future__ import annotations

from datetime import datetime
from io import BytesIO
from math import ceil, isfinite, log10
from pathlib import Path
import os
import threading
import unicodedata

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from camera_replay import CAMERAS, CAMERA_IDS, CONFIRM_MS

W, H = A4
L, R = 40, W - 40
WIDTH = R - L
NAVY, ACCENT, MUTED = "#152F43", "#006F72", "#506575"
RULE, PALE, FAINT = "#CFDCE1", "#EBF4F4", "#F3F7F9"
ORANGE, RED, BLUE = "#B45813", "#B32F36", "#3267A0"
COLORS = {"High": RED, "Moderate": ORANGE, "Low": ACCENT, "Pending": BLUE}
TYPES = ("Cars", "Trucks", "Buses", "Motorcycles")
MIX = (ACCENT, "#345780", "#A86B1B", "#808CA5")
REG, SEMI, BOLD = "TrafficRegular", "TrafficMedium", "TrafficBold"
LOCK = threading.RLock()
FIRST_ROWS, EXTRA_ROWS = 8, 28


def _fonts():
    if REG in pdfmetrics.getRegisteredFontNames():
        return
    base = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"
    names = ("segoeui.ttf", "seguisb.ttf", "segoeuib.ttf")
    if not all((base / name).is_file() for name in names):
        from matplotlib import get_data_path
        base = Path(get_data_path()) / "fonts" / "ttf"
        names = ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf")
    for label, name in zip((REG, SEMI, BOLD), names):
        pdfmetrics.registerFont(TTFont(label, str(base / name)))


def _value(x, digits=2):
    if x is None or not isfinite(float(x)):
        return "N/A"
    return f"{float(x):,.{digits}f}"


def _clean(s):
    return " ".join("".join(c if not unicodedata.category(c).startswith("C") else " "
                            for c in str(s)).split())


def _fit(text, face, size, width):
    if pdfmetrics.stringWidth(text, face, size) <= width:
        return text
    # Keep the extension visible for recordings with long names.
    end = text[-9:] if len(text) > 21 and "." in text[-6:] else ""
    if pdfmetrics.stringWidth("..." + end, face, size) >= width:
        end = ""
    n, m = 0, len(text)
    while n < m:
        mid = (n + m + 1) // 2
        if pdfmetrics.stringWidth(text[:mid] + "..." + end, face, size) <= width:
            n = mid
        else:
            m = mid - 1
    return text[:n].rstrip() + "..." + end


class Report:
    def __init__(self, assignments, tracks, camera_id, generated_at):
        self.recordings = assignments
        self.tracks = {c: tracks[c] for c in CAMERA_IDS if c in tracks and assignments.get(c)
                       and (camera_id is None or camera_id == c)}
        if not self.tracks:
            raise ValueError("No usable recording for this report.")
        self.system = camera_id is None
        self.events = {cid: t.alerts(cid) for cid, t in self.tracks.items()}
        self.pages = int(self.system) + sum(
            1 + ceil(max(0, len(rows) - FIRST_ROWS) / EXTRA_ROWS) for rows in self.events.values())
        self.created = generated_at.astimezone()
        self.file = BytesIO()
        self.c = Canvas(self.file, pagesize=A4, pageCompression=1)
        self.c.setTitle("System traffic report" if self.system else f"{camera_id} traffic report")
        self.c.setSubject("Recorded traffic simulation | Complete recordings")
        self.c.setAuthor("Smart Traffic Intelligence")
        self.c.setCreator("Smart Traffic Intelligence")

    def text(self, x, top, s, size=10, face=REG, color=NAVY, align="left", width=None):
        s = _clean(s)
        if width is not None:
            s = _fit(s, face, size, width)
        self.c.setFont(face, size)
        self.c.setFillColor(HexColor(color))
        draw = {"left": self.c.drawString, "right": self.c.drawRightString,
                "center": self.c.drawCentredString}[align]
        draw(x, H - top, s)

    def line(self, x, y, to, color=RULE, thick=.65):
        self.c.setLineWidth(thick)
        self.c.setStrokeColor(HexColor(color))
        self.c.line(x, H - y, to, H - y)

    def box(self, x, y, width, height, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, H - y - height, width, height, stroke=0, fill=1)

    def page(self, title, category, bookmark):
        page = self.c.getPageNumber()
        self.c.bookmarkPage(bookmark)
        self.c.addOutlineEntry(title, bookmark)
        for i, h in enumerate((8, 14, 20)):
            self.box(L + 6 * i, 42 - h, 4, h, (ACCENT, "#51A5A3", NAVY)[i])
        self.text(L+27, 39, "Smart Traffic Intelligence", 11.5, BOLD)
        self.text(R, 38, "RECORDED SIMULATION", 9, BOLD, ACCENT, "right")
        self.line(L, 55, R)
        self.text(L, 91, title, 24, BOLD, width=WIDTH - 115)
        self.text(R, 88, category, 9, BOLD, MUTED, "right", 110)
        self.line(L, 784, R)
        stamp = self.created.strftime("%d %b %Y  %H:%M  UTC%z")
        stamp = stamp[:-2]+":"+stamp[-2:]
        self.text(L, 805, "Generated " + stamp, 8.7, REG, MUTED)
        self.text(R, 805, f"{page:02d}  /  {self.pages:02d}", 9.5, BOLD, NAVY, "right")

    def metrics(self, pairs):
        self.box(L, 143, WIDTH, 66, PALE)
        self.box(L, 143, 3, 66, ACCENT)
        for j, (label, value) in enumerate(pairs):
            x = L + j * WIDTH / 4
            if j:
                self.box(x, 155, .6, 42, "#C2D7D9")
            self.text(x+13, 164, label, 9.2, SEMI, MUTED, width=WIDTH/4-20)
            self.text(x+13, 193, value, 20, BOLD, NAVY, width=WIDTH/4-17)

    def row(self, y, columns, values, header=False, tint=False, colors=None, height=22):
        if header or tint:
            self.box(L, y, WIDTH, height, NAVY if header else FAINT)
        for i, ((x, align, w), s) in enumerate(zip(columns, values)):
            color = "#FFFFFF" if header else (colors or {}).get(i, NAVY)
            face = SEMI if header or i == 0 else REG
            self.text(x, y+height/2+3.3, s, 8.9 if header else 9.5, face, color, align, w)
        if not header:
            self.line(L, y+height, R, "#DFE7EA", .45)

    def system_summary(self):
        self.page("System traffic report", "ALL CAMERAS", "system")
        self.text(L, 114, "Kütahya   /   Full recordings   /   Camera locations are illustrative.", 10, REG, MUTED)
        total = sum(int(t.data.iloc[-1]["Total Vehicles"]) for t in self.tracks.values())
        event_count = sum(len(e) for e in self.events.values())
        footage = sum(t.last for t in self.tracks.values())
        self.metrics([("Cameras with data", f"{len(self.tracks)} / {len(CAMERA_IDS)}"),
                      ("Crossings", f"{total:,}"), ("Confirmed alerts", f"{event_count:,}"),
                      ("Footage (s)", _value(footage, 3))])
        self.text(L, 229, "Crossings are summed across recordings. The same vehicle may appear in more than one clip.",
                  9.4, SEMI, ACCENT)
        self.text(L, 264, "Camera comparison", 14, BOLD)
        cols = [(L+9,"left",61), (L+140,"right",65), (L+216,"right",67),
                (L+310,"right",84), (L+376,"right",56), (R-9,"right",105)]
        self.row(278, cols, ["Camera","Length (s)","Crossings","Flow (veh/min)","Alerts","Final level"], True, height=24)
        for j, cid in enumerate(CAMERA_IDS):
            track = self.tracks.get(cid)
            if track is None:
                level = "Unavailable" if self.recordings.get(cid) else "Unassigned"
                vals = [cid, "-", "-", "-", "-", level]
            else:
                last = track.data.iloc[-1]
                level = last["Congestion Level"]
                vals = [cid, _value(track.last, 3), _value(last["Total Vehicles"],0),
                        _value(last["Traffic Flow"]), str(len(self.events[cid])), level]
            self.row(302 + j*26, cols, vals, tint=j%2==1, colors={5:COLORS.get(level, MUTED)}, height=26)
        self.text(L, 405, "Confirmed congestion", 14, BOLD)
        for dx, name, color in [(0,"Recording", "#CBD9E2"), (82,"Moderate", ORANGE), (164,"High", RED)]:
            self.box(R-209+dx, 397, 10, 7, color)
            self.text(R-195+dx, 404, name, 8.6, SEMI, MUTED)
        length = max(t.last for t in self.tracks.values()) or 1
        left, right = L+65, R-6
        scale = (right-left)/length
        for i,cid in enumerate(CAMERA_IDS):
            y = 429+22*i
            self.text(L, y+3, cid, 9, SEMI)
            self.line(left,y,right,"#E2EAED",.7)
            if cid not in self.tracks:
                self.text(left+2,y+3,"No data",8.2,REG,MUTED)
                continue
            self.box(left, y-5, max(.7,self.tracks[cid].last*scale), 10, "#CBD9E2")
            for _,start,end,_,level,*_ in self.events[cid]:
                self.box(left+start*scale, y-5, max(.5,(end-start)*scale),10,COLORS[level])
        for i in range(5):
            self.text(left+i*(right-left)/4,498,f"{length*i/4:.2f} s",8.3,REG,MUTED,
                      "left" if i==0 else "right" if i==4 else "center")
        self.text(L, 519, "Time starts at the beginning of each clip. The recordings may come from different times.",9,REG,MUTED)
        self.text(L, 551, "Crossings by vehicle type", 14, BOLD)
        counts = [sum(int(t.data.iloc[-1][k]) for t in self.tracks.values()) for k in TYPES]
        self.box(L,565,WIDTH,11,PALE)
        x = L
        for n,color in zip(counts,MIX):
            width = WIDTH*n/(sum(counts) or 1)
            if n:
                self.box(x,565,width,11,color)
            x += width
        for j,(key,n,color) in enumerate(zip(TYPES,counts,MIX)):
            x = L + j*WIDTH/4
            self.box(x,590,7,7,color)
            self.text(x+12, 597, f"{key}   {n:,}",9.5,SEMI,width=WIDTH/4-13)
        self.text(L, 635, "Recording sources", 14, BOLD)
        for j, cid in enumerate(CAMERA_IDS):
            item = self.recordings.get(cid)
            y = 662 + 27*j
            self.line(L, y-16, R)
            self.text(L,y,cid,9.2,SEMI)
            self.text(L+62,y,item["name"] if item else "No recording",9.4,REG,NAVY,width=194)
            note = self.source_note(cid) if item else "Not included"
            if item and cid not in self.tracks:
                note = "Files unavailable. Excluded from totals."
            self.text(R,y,note,8.9,REG,MUTED,"right",246)
        self.line(L,727,R)
        self.text(L,748,f"An alert requires at least {CONFIRM_MS/1000:.2f} seconds of continuous moderate or high congestion.",9,REG,MUTED)
        self.text(L,763,"Camera pages include the individual measurements and the full alert log.",9,REG,MUTED)
        self.c.showPage()

    def source_note(self,cid):
        item = self.recordings[cid]
        return item.get("sample_note") or ("Original project recording" if item["id"]=="original" else "Uploaded recording")

    def mix_and_frame(self, cid):
        track = self.tracks[cid]
        last = track.data.iloc[-1]
        count = int(last["Total Vehicles"])
        self.text(L,240,"Vehicle mix",14,BOLD)
        self.text(L+285,240,"Final frame",14,BOLD)
        self.line(L,252,L+246)
        self.line(L+285,252,R)
        for j, (cls, color) in enumerate(zip(TYPES,MIX)):
            n = int(last[cls])
            y = 270+j*20
            self.text(L,y,cls,9.6,REG)
            self.box(L+81,y-7,90,7,"#E6EEF1")
            if n and count:
                self.box(L+81,y-7,90*n/count,7,color)
            self.text(L+198,y,f"{n:,}",9.5,SEMI,NAVY,"right",43)
            self.text(L+246,y,f"{100*n/count:.1f}%" if count else "-",9.2,REG,MUTED,"right",47)
        frame = track.frame(track.last)
        level = last["Congestion Level"]
        for j,(label,value,color) in enumerate((
            ("Congestion level",level,COLORS.get(level,MUTED)),
            ("Score out of 100",_value(last.get("Congestion Score")),NAVY),
            ("Mean speed (px/s)",_value(last["Average Speed"]),NAVY),
            ("Map state",frame.status,COLORS.get(frame.status,MUTED)),
        )):
            self.text(L+285,270+j*20,label,9.7,REG)
            self.text(R,270+j*20,value,10,SEMI,color,"right",100)

    def vehicle_chart(self,track):
        df = track.data
        self.text(L,365,"Vehicles in view",14,BOLD)
        self.text(R,364,f"Average per frame   {_value(df.iloc[-1]['Average Vehicles'])}",9.6,SEMI,ACCENT,"right")
        y = df["Current Vehicles"].to_numpy(dtype=float)
        times = df["Time"].to_numpy(dtype=float)
        maximum = max(0,float(np.max(y)))
        base = 10 ** max(0,int(log10(max(1,maximum)))-1)
        upper = max(4,ceil(maximum/(4*base))*4*base)
        left,right,top,bottom = L+30,R-3,382,466
        for i in range(5):
            yt = bottom - i*(bottom-top)/4
            self.line(left,yt,right,"#DBE6EB",.6)
            self.text(left-8,yt+3,f"{int(upper*i/4):,}",8.1,REG,MUTED,"right")
        duration = track.last if track.last > 0 else 1
        for i in range(5):
            self.text(left+(right-left)*i/4,483,f"{i*duration/4:.2f} s",8.3,REG,MUTED,
                      "left" if i==0 else "right" if i==4 else "center")
        # Retain peaks and troughs for long clips without creating enormous PDFs.
        if len(y)>1200:
            indices = [0,len(y)-1]
            for part in np.array_split(np.arange(len(y)),500):
                indices.extend([part[np.argmin(y[part])],part[np.argmax(y[part])]])
            idx = np.unique(indices)
            times, y = times[idx], y[idx]
        points = [(left+(right-left)*min(1,max(0,ts/duration)),
                   H-bottom+(bottom-top)*v/upper) for ts,v in zip(times,y)]
        if len(points)>1:
            path = self.c.beginPath()
            path.moveTo(*points[0])
            for p in points[1:]:
                path.lineTo(*p)
            self.c.setStrokeColor(HexColor(ACCENT))
            self.c.setLineWidth(1.45)
            self.c.setLineJoin(1)
            self.c.drawPath(path,stroke=1,fill=0)
        self.c.setFillColor(HexColor(ACCENT))
        self.c.circle(*points[-1],2.1,fill=1,stroke=0)
        if not maximum:
            self.text((left+right)/2,426,"No vehicles detected in this recording",10,SEMI,MUTED,"center")

    def alert_rows(self, rows, top, height):
        cols = [(L+9,"left",74),(L+135,"right",54),(L+197,"right",57),(L+271,"right",69),
                (L+340,"right",63),(L+419,"right",75),(R-9,"right",82)]
        self.row(top,cols,["Level","Start (s)","End (s)","Length (s)","Vehicles","Speed (px/s)","Flow (veh/min)"],
                 header=True,height=23)
        if not rows:
            self.box(L,top+23,WIDTH,47,FAINT)
            self.text(L+11,top+51,"No confirmed congestion alerts in this recording.",10,SEMI,MUTED)
        for j,(_,start,end,duration,level,vehicles,speed,flow) in enumerate(rows):
            self.row(top+23+height*j,cols,[level,_value(start,3),_value(end,3),_value(duration,3),
                                             _value(vehicles),_value(speed),_value(flow)],
                     tint=j%2==1,colors={0:COLORS.get(level,NAVY)},height=height)

    def camera_pages(self,cid):
        item = self.recordings[cid]
        track = self.tracks[cid]
        data = track.data
        last = data.iloc[-1]
        events = self.events[cid]
        self.page(f"{cid}   /   {CAMERAS[cid].location}", "CAMERA REPORT", cid)
        self.text(L,112,item["name"],10.4,SEMI,NAVY,width=310)
        self.text(R,112,f"{len(data):,} {'frame' if len(data)==1 else 'frames'}   /   {track.last:,.3f} s",9.5,SEMI,MUTED,"right",190)
        self.text(L,129,self.source_note(cid) + "   /   Illustrative location",9,REG,ACCENT,width=280)
        saved = datetime.fromisoformat(item["saved"]).strftime("%d %b %Y  %H:%M")
        self.text(R,129,f"Analysis saved {saved}",9,REG,MUTED,"right",225)
        self.metrics([("Crossings",_value(last["Total Vehicles"],0)),
                      ("Flow (veh/min)",_value(last["Traffic Flow"])),
                      ("Peak in view",_value(last["Peak Vehicles"],0)),
                      ("Confirmed alerts",f"{len(events):,}")])
        self.mix_and_frame(cid)
        self.vehicle_chart(track)
        self.text(L,518,"Confirmed congestion",14,BOLD)
        label = f"1-{FIRST_ROWS} of {len(events):,}" if len(events)>FIRST_ROWS else "Full recording"
        self.text(R,517,label,9.5,SEMI,ACCENT,"right")
        self.text(L,537,f"Minimum duration {CONFIRM_MS/1000:.2f} s. Vehicles, speed and flow are averages over each event.",
                  9,REG,MUTED)
        self.alert_rows(events[:FIRST_ROWS],549,20)
        if len(events) < FIRST_ROWS and track.frame(track.last).status == "Pending":
            self.text(L,727,"The final congestion level had not lasted long enough to trigger an alert when the clip ended.",
                      9,REG,MUTED)
        self.line(L,745,R)
        self.text(L,764,"YOLO11s   /   BoT-SORT   /   Majority vote over 10 frames",8.8,SEMI,MUTED)
        self.text(R,764,f"Counting line   {item['percent']:.1f}% from top",8.8,REG,MUTED,"right")
        self.c.showPage()
        # Balance continuation pages to avoid an almost empty final sheet.
        remaining = len(events) - FIRST_ROWS
        if remaining <= 0:
            return
        chunk = ceil(remaining / ceil(remaining / EXTRA_ROWS))
        for start in range(FIRST_ROWS,len(events),chunk):
            page = events[start:start+chunk]
            self.page(f"{cid}   /   Alert log", "CONTINUED", f"{cid}-log-{start}")
            self.text(L,115,item["name"],10,SEMI,width=320)
            self.text(R,115,f"{start+1:,}-{start+len(page):,} of {len(events):,}",10,SEMI,ACCENT,"right")
            self.alert_rows(page,137,min(24, 578 / len(page)))
            self.text(L,763,"Times are relative to the recording. Vehicles, speed and flow are event averages.",9,REG,MUTED)
            self.c.showPage()

    def render(self):
        if self.system:
            self.system_summary()
        for cid in self.tracks:
            self.camera_pages(cid)
        self.c.save()
        return self.file.getvalue()


def build_report(assignments, tracks, camera_id=None, *, generated_at=None):
    """Return a single PDF. The caller supplies a snapshot, independent of the replay clock."""
    with LOCK:
        _fonts()
        return Report(assignments, tracks, camera_id, generated_at or datetime.now().astimezone()).render()
