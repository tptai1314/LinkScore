
import csv
import html
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

configuration = json.loads(Path("audit/reference_sources.json").read_text(encoding="utf-8"))
manual = configuration["manual"]
refs = configuration["refs"]
trans = str.maketrans({"é":r"{\'e}","è":r"{\`e}","ö":r"{\"o}","ü":r"{\"u}","í":r"{\'i}","á":r"{\'a}","š":r"{\v s}","ć":r"{\'c}","č":r"{\v c}","ł":r"{\l}","ø":r"{\o}","Ø":r"{\O}","Ú":r"{\'U}","ñ":r"{\~n}","’":"'","–":"--","—":"---","‑":"-","α":r"{\ensuremath{\alpha}}"})

def get(url):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent":"LinkScore Citation Verification/1.0"})
            with urlopen(request, timeout=12) as response:
                return response.read().decode("utf-8")
        except OSError:
            if attempt == 2:
                raise
            time.sleep(.5)

def get_doi(doi):
    doc = json.loads(get("https://api.crossref.org/works/" + doi))["message"]
    article = doc["type"] == "journal-article"
    authors = " and ".join(
        author.get("given", "") + " " + author.get("family", author.get("name", ""))
        for author in doc["author"])
    fields = {
        "title": doc["title"][0], "author": authors, "year": doc.get("published-print", doc["issued"])["date-parts"][0][0],
        "journal" if article else "booktitle": doc["container-title"][0],
        "pages": doc.get("page", "").replace("-", "--"), "volume": doc.get("volume",""),
        "number": doc.get("issue",""), "doi": doc["DOI"], "url": "https://doi.org/" + doc["DOI"],
    }
    return "article" if article else "inproceedings", fields

def get_acl(key):
    source = get("https://aclanthology.org/" + key + ".bib")
    fields = {}
    for match in re.finditer(r'(?m)^\s*(\w+)\s*=\s*"([^"]*)"\s*,?', source):
        name, value = match.groups()
        if name in {"author","title","booktitle","year","pages","url","doi","publisher","address"}:
            fields[name] = " ".join(value.split())
    braced = re.search(r"(?m)^\s*author\s*=\s*\{([\s\S]*?)\},\s*\r?\n", source)
    if braced:
        fields["author"] = " ".join(braced.group(1).split())
    return "inproceedings", fields

def get_manual(key, url):
    record = manual[key] + [""] * 3
    kind, author, title, year, venue, pages, volume, doi = record[:8]
    return kind, {
        "author": author, "title": title, "year": year, "pages": pages, "volume": volume,
        "doi": doi, "url": url, ("journal" if kind == "article" else "booktitle" if kind == "inproceedings" else "howpublished"): venue,
    }

def tex(value):
    value = html.unescape(re.sub(r"</?[^>]+>", "", str(value))).translate(trans)
    return re.sub(r"(?<!\\)&", r"\\&", value)

def metadata(row):
    key, service, value, section, claim, locator, level = row
    if service == "local":
        url = "https://openreview.net/forum?id=" + value
        kind, fields = get_manual(key, url)
    elif service == "arxiv":
        url = "https://arxiv.org/abs/" + value
        kind, fields = get_manual(key, url)
    elif service == "manual":
        url = value
        kind, fields = get_manual(key, url)
    elif service == "acl":
        url = "https://aclanthology.org/" + value + "/"
        kind, fields = get_acl(value)
    else:
        url = "https://doi.org/" + value
        kind, fields = get_doi(value)
    if not all(fields.get(k) for k in ("title","author","year")):
        raise ValueError(f"Incomplete citation for {key}: {fields}")
    venue = fields.get("booktitle") or fields.get("journal") or fields.get("howpublished")
    for k in ("title","author","booktitle","journal","howpublished","publisher"):
        if k in fields and fields[k]:
            fields[k] = tex(fields[k])
    fields["title"] = "{" + fields["title"] + "}"
    components = ",\n".join(f"  {name} = {{{data}}}" for name, data in fields.items() if data)
    bib = f"@{kind}{{{key},\n{components}\n}}"
    identifier = fields.get("doi") or (value if service == "arxiv" else url)
    entry = [key, fields["title"], fields["author"], fields["year"], venue, identifier, url,
             level, section, claim, locator,
             "Local PDF and index verified. Recheck anonymous publication status." if service == "local" else ""]
    return bib, entry

def checked(row):
    try:
        return metadata(row)
    except Exception as exc:
        print(row[0], repr(exc), flush=True)
        raise

with ThreadPoolExecutor(max_workers=10) as pool:
    items = list(pool.map(checked, refs))
Path("references_verified.bib").write_text("\n\n".join(bib for bib, _ in items) + "\n", encoding="utf-8")
with Path("audit/citation_claim_map.csv").open("w", encoding="utf-8", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["citation_key","paper_title","authors","year","venue","DOI_or_arXiv_or_URL",
                     "verification_source","verification_level","manuscript_section","exact_claim_supported",
                     "source_location","notes"])
    writer.writerows(row for _, row in items)
print(f"Wrote {len(items)} checked records")




