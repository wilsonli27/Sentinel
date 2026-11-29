import requests
import cv2
import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

thread_local = threading.local()

def get_session():
    if not hasattr(thread_local, "session"):
        thread_local.session = requests.Session()
    return thread_local.session

def get_phoenix_candidates():
    url = "https://overpass-api.de/api/interpreter"
    query = """
    [out:json][timeout:90];
    (
      way["building"~"apartments|residential"](33.25,-112.25,33.85,-111.80);
      relation["building"~"apartments|residential"](33.25,-112.25,33.85,-111.80);
    );
    out center;
    """
    try:
        res = requests.post(url, data={'data': query}, headers={'User-Agent': 'PhxSIFT/1.0'}, timeout=90)
        if res.status_code == 200:
            return list(set([(el.get("lat") or el.get("center", {}).get("lat"), 
                              el.get("lon") or el.get("center", {}).get("lon")) 
                             for el in res.json().get("elements", []) if 'lat' in el or 'center' in el]))
    except Exception as e:
        print(f"OSM Error: {e}")
    return []

def process_sift_tile(item, template_kp, template_des, sift):
    lat, lon = item
    zoom = 19 # Matched closer to the dense zoom of your screenshot
    n = 2.0 ** zoom
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1.0 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2.0 * n)
    
    # Using Google Maps Tile Server to match the screenshot's source imagery
    url = f"https://mt1.google.com/vt/lyrs=s&x={xtile}&y={ytile}&z={zoom}"
    session = get_session()
    
    try:
        res = session.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=4)
        if res.status_code == 200:
            tile = cv2.imdecode(np.frombuffer(res.content, np.uint8), cv2.IMREAD_GRAYSCALE)
            if tile is not None:
                # Detect keypoints and descriptors in the satellite tile
                kp, des = sift.detectAndCompute(tile, None)
                if des is None or len(des) < 2:
                    return 0, lat, lon
                
                # FLANN based matcher
                index_params = dict(algorithm=1, trees=5) # FLANN_INDEX_KDTREE
                search_params = dict(checks=50)
                flann = cv2.FlannBasedMatcher(index_params, search_params)
                
                matches = flann.knnMatch(template_des, des, k=2)
                
                # Lowe's ratio test to find strong keypoint matches
                good_matches = 0
                for m, n in matches:
                    if m.distance < 0.75 * n.distance:
                        good_matches += 1
                        
                return good_matches, lat, lon
    except Exception:
        pass
    return 0, lat, lon

def run_sift_scan(template_path="image_fedb8f.jpg", top_k=20):
    template_img = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
    if template_img is None:
        print(f"Error loading {template_path}")
        return
        
    sift = cv2.SIFT_create()
    template_kp, template_des = sift.detectAndCompute(template_img, None)
    
    coords = get_phoenix_candidates()
    print(f"Loaded {len(coords)} locations. Launching SIFT feature matching swarm...")
    
    scored_candidates = []
    processed = 0
    
    # High concurrency for rapid processing
    with ThreadPoolExecutor(max_workers=25) as executor:
        futures = {executor.submit(process_sift_tile, coord, template_kp, template_des, sift): coord for coord in coords}
        for future in as_completed(futures):
            score, lat, lon = future.result()
            processed += 1
            if score > 10: # Only save locations with more than 10 strong structural matches
                scored_candidates.append((score, lat, lon))
            if processed % 500 == 0:
                print(f"Scanned {processed}/{len(coords)} locations...")

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    
    print(f"\nScan complete. Top {min(top_k, len(scored_candidates))} keypoint matches:")
    for rank, (score, lat, lon) in enumerate(scored_candidates[:top_k], start=1):
        maps_url = f"https://www.google.com/maps/@{lat},{lon},19z/data=!3m1!1e3"
        print(f"#{rank} | Strong SIFT Matches: {score} | {maps_url}")

if __name__ == "__main__":
    run_sift_scan()