"""Fetch papers about the side effects of a medicine from PubMed."""

import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass

import requests

SERVICE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
# The people who index PubMed mark the papers that are about harm done by a medicine.
ABOUT_HARM = '("adverse effects"[sh] OR "chemically induced"[sh] OR "toxicity"[sh])'


@dataclass
class Paper:
    pmid: str
    title: str
    abstract: str
    year: str

    @property
    def url(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


def build_query(medicine: str, field: str = "Title/Abstract") -> str:
    # Quotes and brackets have a meaning in a PubMed search, so none may come from the name.
    name = " ".join("".join(c if c.isalnum() or c in "-'" else " " for c in medicine).split())
    return f'"{name}"[{field}] AND {ABOUT_HARM} AND hasabstract AND english[la]'


def _get(page: str, **params) -> requests.Response:
    params = {"db": "pubmed", "tool": "side-effect-finder", **params}
    response = requests.get(f"{SERVICE}/{page}.fcgi", params=params, timeout=30)
    response.raise_for_status()
    return response


def search_papers(medicine: str, limit: int = 60) -> list[Paper]:
    """Papers about harm done by the medicine. Those with its name in the title come first."""
    ids: list[str] = []
    for field in ("Title", "Title/Abstract"):
        if len(ids) < limit:
            answer = _get(
                "esearch", term=build_query(medicine, field), retmax=limit, retmode="json",
                sort="relevance",
            ).json()
            ids += [one for one in answer["esearchresult"].get("idlist", []) if one not in ids]
    if not ids:
        return []
    return parse_papers(_get("efetch", id=",".join(ids[:limit]), retmode="xml").content)


def parse_papers(xml: bytes) -> list[Paper]:
    papers = []
    for article in ElementTree.fromstring(xml).iter("PubmedArticle"):
        # itertext, because a title or an abstract can have italics and subscripts in it
        parts = ["".join(p.itertext()).strip() for p in article.findall(".//Abstract/AbstractText")]
        title = article.find(".//ArticleTitle")
        date = article.find(".//JournalIssue/PubDate")
        year = "" if date is None else date.findtext("Year") or date.findtext("MedlineDate", "")[:4]
        papers.append(Paper(
            pmid=article.findtext("./MedlineCitation/PMID", ""),
            title="" if title is None else " ".join("".join(title.itertext()).split()),
            abstract=" ".join(" ".join(parts).split()),
            year=year,
        ))
    return papers
