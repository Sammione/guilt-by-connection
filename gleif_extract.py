"""Extract a compact company network from GLEIF's public golden copy (Level 1 and Level 2 data).

Run where the internet is open (for example a Kaggle notebook with Internet on):
    pip install requests
    python gleif_extract.py
It downloads the latest Level 2 relationship file and Level 1 entity file from goldencopy.gleif.org,
keeps active "directly consolidated by" links (child -> direct parent), and writes one small file:
    gleif_network.npz   nodes (index, ISO country of legal address, ISO country of headquarters),
                        edges (child index, parent index)
No names or LEIs are kept. Upload gleif_network.npz to the project.
"""
import csv, io, sys, zipfile, requests, numpy as np

BASE = 'https://goldencopy.gleif.org/api/v2/golden-copies/publishes/{}/latest.csv'
csv.field_size_limit(sys.maxsize)

def stream_zip_csv(kind):
    print('downloading', kind, flush=True)
    r = requests.get(BASE.format(kind), stream=True, timeout=600); r.raise_for_status()
    buf = io.BytesIO()
    for chunk in r.iter_content(1 << 20): buf.write(chunk)
    buf.seek(0); z = zipfile.ZipFile(buf)
    name = [n for n in z.namelist() if n.lower().endswith('.csv')][0]
    return csv.reader(io.TextIOWrapper(z.open(name), encoding='utf-8', newline=''))

def col(header, *suffixes):
    for s in suffixes:
        for i, h in enumerate(header):
            if h == s or h.endswith('.' + s) or h.endswith(s): return i
    raise KeyError(suffixes)

# Level 2: relationships
rd = stream_zip_csv('rr'); h = next(rd)
i_start = col(h, 'Relationship.StartNode.NodeID'); i_end = col(h, 'Relationship.EndNode.NodeID')
i_type = col(h, 'Relationship.RelationshipType'); i_stat = col(h, 'Relationship.RelationshipStatus')
pairs = []
for row in rd:
    if row[i_type] == 'IS_DIRECTLY_CONSOLIDATED_BY' and row[i_stat] == 'ACTIVE':
        pairs.append((row[i_start], row[i_end]))
print('direct parent links', len(pairs), flush=True)
need = {a for p in pairs for a in p}

# Level 1: countries of the entities in those links
rd = stream_zip_csv('lei2'); h = next(rd)
i_lei = col(h, 'LEI'); i_lc = col(h, 'Entity.LegalAddress.Country'); i_hc = col(h, 'Entity.HeadquartersAddress.Country')
country = {}
for row in rd:
    if row[i_lei] in need: country[row[i_lei]] = (row[i_lc], row[i_hc])
print('entities with a country', len(country), 'of', len(need), flush=True)

leis = sorted(country); idx = {l: k for k, l in enumerate(leis)}
edges = np.array([(idx[a], idx[b]) for a, b in pairs if a in idx and b in idx], dtype=np.int32)
legal = np.array([country[l][0] for l in leis]); hq = np.array([country[l][1] for l in leis])
np.savez_compressed('gleif_network.npz', edges=edges, legal_country=legal, hq_country=hq)
print('saved gleif_network.npz:', len(leis), 'entities,', len(edges), 'links')
