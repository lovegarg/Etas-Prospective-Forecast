#!/usr/bin/env python3
"""
Verify all DOIs in references.bib against Crossref API.
Usage: python3 scripts/verify_citations.py [references.bib]
"""
import sys
import time
import requests
from pathlib import Path

try:
    import bibtexparser
except ImportError:
    print("pip install bibtexparser")
    sys.exit(1)

CROSSREF_API = "https://api.crossref.org/works/"
RATE_LIMIT_DELAY = 0.1  # 10 req/s polite limit


def fetch_crossref(doi):
    """Fetch metadata from Crossref for a DOI."""
    url = CROSSREF_API + doi
    try:
        response = requests.get(
            url, headers={'User-Agent': 'LiberWXR-citation-check/1.0'}, timeout=10
        )
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json().get('message', {})
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            return None
        raise
    except Exception as e:
        print(f"  ERROR fetching {doi}: {e}")
        return None


def get_field(entry_dict, key, default=''):
    """Get field value from bibtexparser Field dict."""
    val = entry_dict.get(key)
    if val is None:
        return default
    return val.value if hasattr(val, 'value') else str(val)


def normalize(s):
    """Normalize string for comparison."""
    return ' '.join(s.lower().strip().split())


def compare_fields(bib_entry, crossref_data):
    """Compare bib entry fields against Crossref data. Returns list of mismatches."""
    mismatches = []

    # Title
    bib_title = normalize(get_field(bib_entry, 'title', ''))
    cf_title = normalize(
        crossref_data.get('title', [''])[0] if crossref_data.get('title') else ''
    )
    if bib_title and cf_title and bib_title != cf_title:
        mismatches.append(
            "title: bib='{}...' vs cf='{}...'".format(
                get_field(bib_entry, 'title')[:80],
                crossref_data.get('title', [''])[0][:80]
            )
        )

    # Year
    bib_year = str(get_field(bib_entry, 'year', '')).strip()
    cf_year = str(
        crossref_data.get('published-print', {}).get('date-parts', [[None]])[0][0]
        or crossref_data.get('published-online', {}).get('date-parts', [[None]])[0][0]
        or crossref_data.get('issued', {}).get('date-parts', [[None]])[0][0]
        or ''
    )
    if bib_year and cf_year and bib_year != cf_year:
        mismatches.append(f"year: bib={bib_year} vs cf={cf_year}")

    # Journal
    bib_journal = normalize(get_field(bib_entry, 'journal', ''))
    cf_journal = normalize(
        crossref_data.get('container-title', [''])[0]
        if crossref_data.get('container-title') else ''
    )
    if bib_journal and cf_journal and bib_journal != cf_journal:
        mismatches.append(
            "journal: bib='{}' vs cf='{}'".format(
                get_field(bib_entry, 'journal'),
                crossref_data.get('container-title', [''])[0]
            )
        )

    # Volume
    bib_vol = str(get_field(bib_entry, 'volume', '')).strip()
    cf_vol = str(crossref_data.get('volume', '')).strip()
    if bib_vol and cf_vol and bib_vol != cf_vol:
        mismatches.append(f"volume: bib={bib_vol} vs cf={cf_vol}")

    # Issue
    bib_issue = str(get_field(bib_entry, 'number', '')).strip()
    cf_issue = str(crossref_data.get('issue', '')).strip()
    if bib_issue and cf_issue and bib_issue != cf_issue:
        mismatches.append(f"issue: bib={bib_issue} vs cf={cf_issue}")

    # Pages
    bib_pages = get_field(bib_entry, 'pages', '').replace('--', '-').replace('\u2013', '-').strip()
    cf_pages = crossref_data.get('page', '').replace('--', '-').replace('\u2013', '-').strip()
    if bib_pages and cf_pages and bib_pages != cf_pages:
        mismatches.append(f"pages: bib={bib_pages} vs cf={cf_pages}")

    # Authors (first author only for simplicity)
    bib_authors = get_field(bib_entry, 'author', '')
    cf_authors = crossref_data.get('author', [])
    if bib_authors and cf_authors:
        first_author = bib_authors.split(' and ')[0] if ' and ' in bib_authors else bib_authors
        if ',' in first_author:
            bib_first = normalize(first_author.split(',')[0].strip())
        else:
            bib_first = normalize(first_author.strip().split()[-1])
        cf_first = normalize(cf_authors[0].get('family', '') if cf_authors else '')
        if bib_first and cf_first and bib_first != cf_first:
            mismatches.append(
                "first_author: bib='{}...' vs cf='{}'".format(
                    bib_authors.split(' and ')[0][:40],
                    cf_authors[0].get('family', '')
                )
            )

    return mismatches


def main():
    bib_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('overleaf-project/references.bib')

    with open(bib_path) as f:
        db = bibtexparser.parse_string(f.read())

    print(f"Checking {len(db.entries)} entries in {bib_path}")
    print("=" * 80)

    errors = 0

    for i, entry in enumerate(db.entries):
        doi = entry.fields_dict.get('doi')
        if not doi:
            print(f"[{i+1:2d}] {entry.key:30s} : NO DOI - SKIP")
            continue

        doi_val = doi.value if hasattr(doi, 'value') else str(doi)

        print(f"[{i+1:2d}] {entry.key:30s} : {doi_val}")
        cf = fetch_crossref(doi_val)
        if cf is None:
            print("  NOT FOUND in Crossref")
            errors += 1
        else:
            mismatches = compare_fields(entry.fields_dict, cf)
            if mismatches:
                print("  MISMATCHES:")
                for m in mismatches:
                    print(f"  - {m}")
                errors += 1
            else:
                print("  OK")

        time.sleep(RATE_LIMIT_DELAY)

    print("=" * 80)
    print(f"Total entries checked: {len(db.entries)}")
    print(f"Entries with issues: {errors}")
    if errors == 0:
        print("All DOIs verified \u2713")
        return 0
    else:
        print(f"Found {errors} entries with issues")
        return 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
