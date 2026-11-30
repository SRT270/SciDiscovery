from scidiscovery.literature import Paper, make_cite_key
from scidiscovery.literature.arxiv_client import build_query, parse_feed
from scidiscovery.literature.pubmed_client import parse_efetch

ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
 <entry>
  <id>http://arxiv.org/abs/2401.01234v2</id>
  <published>2024-01-03T00:00:00Z</published>
  <title>Calibrated   Gradient Boosting
   for Tabular Data</title>
  <summary>We propose a method.</summary>
  <author><name>Jane Doe</name></author><author><name>John Roe</name></author>
  <arxiv:doi>10.1000/xyz</arxiv:doi>
  <link title="pdf" href="http://arxiv.org/pdf/2401.01234v2" rel="related" type="application/pdf"/>
  <arxiv:primary_category term="cs.LG"/>
 </entry>
</feed>"""

PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet><PubmedArticle>
 <MedlineCitation><PMID>38123456</PMID><Article>
  <Journal><JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue><Title>J Med AI</Title></Journal>
  <ArticleTitle>Deep learning for <i>sepsis</i> prediction</ArticleTitle>
  <Abstract><AbstractText Label="BACKGROUND">Sepsis is deadly.</AbstractText>
            <AbstractText Label="RESULTS">AUC 0.85.</AbstractText></Abstract>
  <AuthorList><Author><LastName>Kim</LastName><ForeName>Ann</ForeName></Author></AuthorList>
 </Article></MedlineCitation>
 <PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/abc</ArticleId><ArticleId IdType="pmc">PMC999</ArticleId></ArticleIdList></PubmedData>
</PubmedArticle></PubmedArticleSet>"""


def test_parse_arxiv_feed():
    [p] = parse_feed(ARXIV_XML)
    assert p.paper_id == "arxiv:2401.01234"
    assert p.title == "Calibrated Gradient Boosting for Tabular Data"
    assert p.authors == ["Jane Doe", "John Roe"]
    assert p.year == 2024 and p.doi == "10.1000/xyz"
    assert p.pdf_url.startswith("https://arxiv.org/pdf/")
    assert "cs.LG" in p.venue


def test_arxiv_query_builder():
    q = build_query("calibration of gradient boosting on tabular data")
    assert "all:calibration" in q and "+AND+" in q and "all:of" not in q


def test_parse_pubmed():
    [p] = parse_efetch(PUBMED_XML)
    assert p.paper_id == "pubmed:38123456"
    assert p.title == "Deep learning for sepsis prediction"
    assert "BACKGROUND: Sepsis is deadly." in p.abstract and "RESULTS" in p.abstract
    assert p.authors == ["Ann Kim"] and p.year == 2023 and p.doi == "10.1/abc"
    assert "PMC999" in p.pdf_url


def test_cite_keys_unique():
    keys = set()
    p = Paper(paper_id="x", source="arxiv", title="Towards Robust Calibration", authors=["Jane Doe"], year=2024)
    k1 = make_cite_key(p, keys)
    k2 = make_cite_key(p, keys)
    assert k1 == "doe2024robust"
    assert k2 != k1 and k2.startswith("doe2024robust")
