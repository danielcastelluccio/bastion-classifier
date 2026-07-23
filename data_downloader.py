import datetime
import os
import random
import requests
import subprocess
import sys

BASE_URL = "https://api.mcsrranked.com"

recent_match = requests.get(f"{BASE_URL}/matches?count=1").json()["data"][0]["id"]

before = random.randint(recent_match - 100000, recent_match)

for_test = False
if len(sys.argv) >= 2 and sys.argv[1] == "for_test":
    for_test = True

while True:
    matches = requests.get(f"{BASE_URL}/matches?count=100&before={before}").json()["data"]

    for match in matches:
        if match["id"] < before:
            before = match["id"]

        if len(match["vod"]) == 0:
            continue

        match = requests.get(f"{BASE_URL}/matches/{match["id"]}").json()["data"]

        vod = match["vod"][0]
        vod_uuid = vod["uuid"]
        vod_url = vod["url"]
        vod_start = vod["startsAt"]

        match_start = int(match["date"] - match["result"]["time"] / 1000)

        vod_link = f"{vod_url}?t={match_start - vod_start}s"

        bastion_enter_time = None
        for event in reversed(match["timelines"]):
            if event["uuid"] != vod_uuid:
                continue

            if event["type"] == "nether.find_bastion":
                bastion_enter_time = int(event["time"] / 1000)
            elif event["type"] == "projectelo.timeline.death":
                bastion_enter_time = None
                break
            elif event["type"] == "nether.find_fortress":
                break

        if bastion_enter_time is None:
            continue

        print(f"Downloading {match["id"]}")

        capture_start = match_start - vod_start + bastion_enter_time
        capture_end = min(capture_start + 90, match_start - vod_start + int(match["result"]["time"] / 1000))

        bastion_type = match["bastionType"].lower()
        
        process = subprocess.run(["yt-dlp", "-f", "360p", "-o", "temp.mp4", "--download-sections", f"*{datetime.timedelta(seconds = capture_start)}-{datetime.timedelta(seconds = capture_end)}", vod_url], capture_output = True)
        if process.returncode != 0:
            print("Failed :(")
            try:
                os.remove("temp.mp4")
            except:
                pass

            continue

        if for_test:
            output_path = f"test/{match["id"]}_%04d.png"
        else:
            output_path = f"data/bastion/test/{bastion_type}/{match["id"]}_%04d.png"

        process = subprocess.run(["ffmpeg", "-i", "temp.mp4", "-vf", "fps=1", output_path], capture_output = True)

        os.remove("temp.mp4")
