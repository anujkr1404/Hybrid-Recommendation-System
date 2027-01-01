from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]
@pytest.mark.skipif(not (ROOT/"artifacts"/"metrics.json").exists(),reason="Train model artifacts first")
def test_app_interactions():
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
    assert not app.exception
    assert any("Popular gaming products" in element.value for element in app.subheader)
    likes=[button for button in app.button if button.label=="♡ Like"]
    assert len(likes)==10
    likes[0].click().run()
    assert not app.exception
    assert any("Recommended for you" in element.value for element in app.subheader)
    next(x for x in app.selectbox if x.label=="Recommendation approach").select("Content").run()
    assert not app.exception

def test_custom_dataset_workflow():
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
    assert not app.exception
    app.radio[0].set_value("Custom dataset").run()
    assert not app.exception
    assert not any("fictional" in b.label.lower() for b in app.button)
    from tests.fixtures import example_data
    r,m=example_data()
    combined=r.merge(m,on="movieId")
    app.file_uploader[0].set_value(("combined.csv",combined.to_csv(index=False).encode(),"text/csv")).run()
    assert not app.exception
    assert any(e.label=="User ID (required)" and e.value=="userId" for e in app.selectbox)
    assert any(e.label=="Item ID (required)" and e.value=="movieId" for e in app.selectbox)
    assert any(e.label=="Text features · TF-IDF" and "title" in e.value for e in app.multiselect)
    next(c for c in app.checkbox if c.label=="I have reviewed the mapping and item features").set_value(True).run()
    next(b for b in app.button if b.label=="Train and evaluate dataset").click().run(timeout=60)
    assert not app.exception
    assert any("Popular items" in s.value for s in app.subheader)
    assert any(m.label=="Interactions" and m.value=="640" for m in app.metric)
    next(b for b in app.button if b.label=="♡ Like").click().run()
    assert not app.exception
    assert any("Recommended for you" in s.value for s in app.subheader)
    app.radio[0].set_value("Use existing dataset").run()
    assert not app.exception
    assert any(s.value in ("Popular gaming products","Popular items") for s in app.subheader)

def test_real_file_upload_widgets():
    from tests.fixtures import example_data
    r,m=example_data()
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
    app.radio[0].set_value("Custom dataset").run()
    app.file_uploader[0].set_value(("ratings.csv",r.to_csv(index=False).encode(),"text/csv"))
    app.file_uploader[1].set_value(("movies.csv",m.to_csv(index=False).encode(),"text/csv"))
    app.run()
    assert not app.exception
    assert any(e.label=="Catalog item ID (join key)" and e.value=="movieId" for e in app.selectbox)
    next(c for c in app.checkbox if c.label=="I have reviewed the mapping and item features").set_value(True).run()
    next(b for b in app.button if b.label=="Train and evaluate dataset").click().run(timeout=60)
    assert not app.exception
    assert any(m.label=="Interactions" and m.value=="640" for m in app.metric)
    assert any("Popular items" in s.value for s in app.subheader)

def test_existing_dataset_selector():
    from recsys.existing_datasets import available
    if "amazon-all-beauty" not in {r["id"] for r in available()}:
        pytest.skip("Additional local datasets not downloaded")
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=90).run()
    selector=next(s for s in app.selectbox if s.label=="Select existing dataset")
    assert selector.value=="video-games"
    selector.set_value("amazon-all-beauty").run(timeout=90)
    assert not app.exception
    assert any(m.label=="Interactions" and m.value=="2,535" for m in app.metric)
    assert any(s.value=="Popular items" for s in app.subheader)
    next(b for b in app.button if b.label=="♡ Like").click().run()
    assert not app.exception
    assert any("Recommended for you" in s.value for s in app.subheader)
    next(s for s in app.selectbox if s.label=="Select existing dataset").set_value("video-games").run()
    assert not app.exception
    assert any("Popular gaming products" in s.value for s in app.subheader)
