"""The real browser (Edge/Chromium, headless) on the local test website."""
import pytest

from conftest import ref_for
from webagent.browser.session import BrowserError, BrowserSession
from webagent.config import settings


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    b = BrowserSession("t-browser", headless=True, channel=settings.browser_channel,
                       live_dir=tmp_path_factory.mktemp("live")).start()
    yield b
    b.close()


def test_snapshot_lists_elements_with_refs(browser, site_url):
    browser.goto(site_url + "/index.html")
    snap = browser.snapshot()
    assert "Tiny Shop" in snap.text
    search = ref_for(snap.text, "Search products")
    assert snap.refs[search]["role"] == "input:search"
    assert ref_for(snap.text, "Contact us", role="link")
    assert "Page text (start):" in snap.text and "Free delivery" in snap.text


def test_a_page_of_empty_ad_spaces_counts_as_blocked(browser, site_url):
    # Live 1 Dec: weather.com showed the agent's browser only "Advertisement" boxes, and the agent came back 4 times.
    from webagent.browser.session import HOLLOW, SITE_BLOCKED, _hollow
    assert HOLLOW in browser.goto(site_url + "/ads-only.html") and SITE_BLOCKED in HOLLOW
    assert HOLLOW in browser.read_text()
    assert HOLLOW not in browser.goto(site_url + "/index.html")      # a normal page
    assert not _hollow("Advertisement " * 6 + "word " * 300)          # a long article with ads is fine
    assert not _hollow("Sign in to your account. Email. Password.")   # a short page with no ads is fine


def test_type_and_submit_search(browser, site_url):
    browser.goto(site_url + "/index.html")
    snap = browser.snapshot()
    msg = browser.type(ref_for(snap.text, "Search products"), "laptop", submit=True)
    assert "search.html" in browser.url and "Enter" in msg
    snap = browser.snapshot()
    assert "Aero Laptop 14" in snap.text and "Silent Mouse" not in snap.text


def test_click_link_select_and_read(browser, site_url):
    browser.goto(site_url + "/search.html?q=laptop")
    snap = browser.snapshot()
    browser.click(ref_for(snap.text, "Aero Laptop 14", role="link"))
    assert browser.url.endswith("product-laptop.html")
    snap = browser.snapshot()
    qty = ref_for(snap.text, "Quantity")
    assert "options: 1, 2, 3" in snap.text
    browser.select(qty, "2")
    text = browser.read_text()
    assert "999.00 JOD" in text and "part 1 of 1" in text


def test_click_reports_new_text_on_the_same_page(browser, site_url):
    browser.goto(site_url + "/product-laptop.html")
    snap = browser.snapshot()
    msg = browser.click(ref_for(snap.text, "Buy now"))
    assert "New text on the page: Order placed for 1 laptop(s)." in msg


def test_new_tab_becomes_active(browser, site_url):
    browser.goto(site_url + "/index.html")
    snap = browser.snapshot()
    msg = browser.click(ref_for(snap.text, "About (new tab)"))
    assert "new tab" in msg.lower()
    assert browser.url.endswith("about.html")
    assert "[tab 2 of 2]" in browser.snapshot().text
    browser.switch_tab(1)
    assert browser.url.endswith("index.html")


def test_unknown_ref_is_a_clear_error(browser, site_url):
    browser.goto(site_url + "/index.html")
    browser.snapshot()
    with pytest.raises(BrowserError, match="no element e999"):
        browser.click("e999")


def test_live_screenshot_is_written(browser, site_url):
    browser.goto(site_url + "/index.html")
    path = browser.save_live()
    assert path and path.exists() and path.stat().st_size > 1000


def test_live_picture_is_sharper_than_the_agents_and_streams_frames(browser, tmp_path, site_url):
    # 7 Dec: the live picture was small, blurry (JPEG 60) and changed once per step
    from io import BytesIO
    from PIL import Image
    b = BrowserSession("t-live", live_dir=tmp_path, live_scale=1.5)   # in the module's browser (one Playwright)
    b._pw, b._browser, b._owns_browser = browser._pw, browser._browser, False
    b._new_context()
    b._on_page(b._context.new_page())
    try:
        b.goto(site_url + "/index.html")
        path = b.save_live()
        assert Image.open(path).size == (1920, 1290)                       # drawn 1.5 times sharper
        assert (tmp_path / "t-live" / "latest.size").read_text() == "1280x860"
        assert Image.open(BytesIO(b.screenshot())).size == (1280, 860)    # what the agent looks at: unchanged
        assert b._cast is not None                                         # its frames are streamed
        before = path.stat().st_mtime_ns
        # The stream sends every 3rd frame: one colour change is one frame (on CI's Linux Chromium, nothing came), so
        # change the page for a second, like a page that loads or scrolls.
        b.page.evaluate("let i = 0; const t = setInterval(() => { document.body.style.background = "
                        "`rgb(${(i * 40) % 255}, 30, 30)`; if (++i > 30) clearInterval(t); }, 30)")
        for _ in range(25):   # a browser call lets frames arrive; a slow CI machine needs more than 0.8 s
            b.page.wait_for_timeout(200)
            if path.stat().st_mtime_ns != before:
                break
        assert path.stat().st_mtime_ns != before
    finally:
        b.close()


def test_bad_address_is_reported(browser):
    with pytest.raises(BrowserError, match="Could not open"):
        browser.goto("http://127.0.0.1:1/nothing")


def test_read_page_reads_the_whole_list_not_the_first_card(browser, site_url):
    # Pages where every product card is an <article> (like many shops) must be read as a whole.
    browser.goto(site_url + "/list.html")
    text = browser.read_text()
    assert "3 results" in text and "Silent Mouse" in text and "Clicky Keyboard" in text
    assert "3 results" in browser.snapshot().text


def test_find_in_page(browser, site_url):
    browser.goto(site_url + "/list.html")
    assert "Clicky Keyboard" in browser.find_text("keyboard") and "Silent Mouse" not in browser.find_text("keyboard")
    assert browser.find_text("zebra").startswith("No paragraph")


def test_long_page_says_how_to_read_the_next_part(browser, site_url):
    browser.goto(site_url + "/list.html")
    first = browser.read_text(1, size=40)  # small parts so the test page has several
    assert "part 1 of" in first and "read_page with part=2" in first and "Scrolling does not change" in first
    whole = browser.read_text()
    assert "part 1 of 1" in whole and "read_page with part=" not in whole


def test_scroll_says_when_an_endless_list_loaded_more(browser, site_url):
    browser.goto(site_url + "/infinite.html")
    out = ""
    for _ in range(4):
        out = browser.scroll("down")
        if "More content loaded" in out:
            break
    assert "More content loaded" in out and "extract or read_page again" in out
    assert "Kettle model 21" in browser.full_text(40000)


def test_opening_a_bot_check_page_says_the_site_blocked_the_browser(browser, site_url):
    out = browser.goto(site_url + "/captcha.html")
    assert "blocked the browser" in out and "another website" in out
    assert "blocked" not in browser.goto(site_url + "/index.html")


def test_finding_a_product_shows_its_own_add_to_cart_button(browser, site_url):
    # 30 "Add to cart" buttons: the page list shows only 2, so the product's own button comes with find_in_page
    browser.goto(site_url + "/cards.html")
    browser.snapshot()
    out = browser.find_text("Steel kettle model 17")
    line = next(l for l in out.splitlines() if "in the same card" in l)
    ref = line.split("in the same card:")[1].split()[0]
    assert "Add to cart" in line
    assert "model 17" in browser.click(ref)


def test_picture_shot_cuts_out_one_picture(browser, site_url):
    # WAQ-98: a whole-page screenshot let the vision model read a link text ("Treasury") as what the photo shows
    import io
    from PIL import Image
    browser.goto(site_url + "/gallery.html")
    snap = browser.snapshot()
    for shot in (browser.picture_shot(), browser.picture_shot(ref_for(snap.text, "Main photo", role="link"))):
        im = Image.open(io.BytesIO(shot)).convert("RGB")
        assert im.width >= 390 and abs(im.width / im.height - 4 / 3) < 0.05      # the 400x300 photo, not the page
        r, g, b = im.getpixel((im.width // 2, im.height // 2))
        assert r > 200 and g < 80 and b < 80                                       # red: the photo itself
    # a text link (a product title): its small card is cut out, so its star picture is seen big (server eval 3 Dec)
    card = Image.open(io.BytesIO(browser.picture_shot(ref_for(snap.text, "Star book", role="link"))))
    assert 200 <= card.width <= 260 and card.height >= 90
    # where a picture is: the main photo is picture 1 (the header icon does not count), the card picture is 2
    assert browser.picture_index(ref_for(snap.text, "Main photo", role="link")) == (1, 2)
    assert browser.picture_index(ref_for(snap.text, "Star book", role="link")) is None
    browser.goto(site_url + "/index.html")
    assert browser.picture_shot(wait_ms=0) is None                                 # no big picture: use the screen


def test_amazons_i_am_human_check_is_seen_as_a_bot_check(browser, site_url):
    # live 3 Dec: Amazon's /checkpoint/ page ("I am human" box) was not seen as a bot check, and the agent ticked it
    out = browser.goto(site_url + "/checkpoint/continue.html")
    assert "blocked the browser" in out and "Take over" in out
    assert browser.snapshot().captcha
    browser.goto(site_url + "/index.html")
    assert not browser.snapshot().captcha


def test_a_web_firewall_block_page_is_seen_as_blocked(browser, site_url):
    # live 3 Dec, from the server: a government site showed "Web Page Blocked! ... Attack ID: 20000051"
    out = browser.goto(site_url + "/blocked.html")
    assert "blocked the browser" in out
    assert browser.snapshot().captcha


def test_a_hidden_recaptcha_badge_is_not_a_captcha_but_a_visible_one_is(browser, site_url):
    # server 6 Dec: aljazeera.com has only the hidden reCAPTCHA badge ("protected by reCAPTCHA"), bbc.com/news the 0x0
    # frame of Google's ad code; both times the agent asked the person to pass a CAPTCHA that was not there.
    out = browser.goto(site_url + "/news-badge.html")
    assert "blocked the browser" not in out
    assert not browser.snapshot().captcha
    out = browser.goto(site_url + "/form-captcha.html")
    assert "blocked the browser" in out
    assert browser.snapshot().captcha


def test_amazons_503_page_is_a_block_page(browser, site_url):
    # local 6 Dec: amazon.eg answered searches with its "something went wrong" page (ref=cs_503_link) and the agent
    # searched 5 more times instead of saying the site blocked the browser
    out = browser.goto(site_url + "/amazon-503.html")
    assert "blocked the browser" in out
    assert browser.snapshot().captcha
    # the same page reached by a search (typed + Enter) is seen too, not only after go_to
    browser.goto(site_url + "/search-to-503.html")
    ref = next(r for r, e in browser.snapshot().refs.items() if "Search" in str(e))
    out = browser.type(ref, "mirror 170 cm", submit=True)
    assert "amazon-503.html" in out and "blocked the browser" in out

def test_a_new_display_size_changes_open_and_new_tabs(browser, site_url):
    """The person picks 900p on the live view: the open tab and tabs opened later get 1600x900."""
    from io import BytesIO

    from PIL import Image

    from webagent.browser.session import DEFAULT_VIEWPORT, DISPLAY_SIZES, display_viewport
    assert display_viewport(None) == DEFAULT_VIEWPORT and display_viewport("bad") == DEFAULT_VIEWPORT
    b = browser.child("t-size")   # its own tabs in the same browser (one Playwright per test module)
    try:
        assert b.set_viewport(DISPLAY_SIZES["720p"]) is True
        b.goto(site_url + "/index.html")
        assert Image.open(BytesIO(b.screenshot())).size == (1280, 720)
        assert b.set_viewport(DISPLAY_SIZES["900p"]) is True
        assert b.set_viewport(DISPLAY_SIZES["900p"]) is False            # the same size again: nothing to do
        assert Image.open(BytesIO(b.screenshot())).size == (1600, 900)
        assert b.page.evaluate("[innerWidth, innerHeight]") == [1600, 900]
        b._on_page(b._context.new_page())                                 # a tab opened later (a pop-up)
        b.goto(site_url + "/index.html")
        assert b.page.evaluate("[innerWidth, innerHeight]") == [1600, 900]
    finally:
        b.close()


def test_code_goes_into_online_code_editors_exactly_as_written(browser, site_url):
    # 6 Dec feedback: Python typed into programiz.com with Enter per line got the editor's own indentation
    # (IndentationError), and each new try was added to the old code
    code = "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\nprint(fib(10))"
    browser.goto(site_url + "/code-editor.html")
    refs = browser.snapshot().refs
    one = next(r for r, e in refs.items() if "Code editor one" in str(e))
    two = next(r for r, e in refs.items() if "Code editor two" in str(e))
    out = browser.type(one, code)
    assert "exactly your code" in out and "set-text function" in out
    assert browser.page.evaluate("() => document.getElementById('ace').env.editor.getValue()") == code
    out = browser.type(two, code, submit=True)
    assert "exactly your code" in out and "in one piece" in out
    assert browser.page.evaluate("() => document.getElementById('cm-text').value") == code   # old code gone, no indent
    out = browser.keys(code, ref=two)   # the keys tool on a code editor takes the same safe way
    assert "exactly your code" in out


def test_a_google_sheet_grid_is_read_from_the_sheets_own_csv_export(browser, monkeypatch):
    # server 6 Dec: the agent read only a notice table, looked at an empty part of the drawn grid and said "no data"
    from webagent.browser.session import SHEET_CELLS
    sheet = "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
    csv_text = "Order,Region,Total\nO1,North,100\nO2,South,40\nO3,North,60\n"
    asked = []

    def get_csv(url):   # context.request does not pass through context.route, so the export GET is faked here
        asked.append(url)
        return None if "gid=5" in url else csv_text   # gid=5: a private tab (Google sends its sign-in page)

    def serve(route):
        route.fulfill(status=200, content_type="text/html", body=(
            "<html><head><title>fake sales - Google Sheets</title></head><body><div>File Edit View</div>"
            "<canvas width=800 height=400></canvas><button>Sheet1</button><button>Sheet2</button></body></html>"))
    monkeypatch.setattr(browser, "_get_csv", get_csv)
    browser._context.route(sheet + "/**", serve)
    try:
        browser.goto(sheet + "/edit?gid=0#gid=0")
        for out in (browser.read_text(), browser.tables(), browser.full_text()):
            assert SHEET_CELLS in out and "O2,South,40" in out
        found = browser.find_text("North")   # find_in_page searches the cells too
        assert "O1,North,100" in found and "O3,North,60" in found
        assert "Total: total 200" in browser.tables() and "By Region: North: 2 rows, Total 160; South" in browser.tables()
        assert asked[0] == sheet + "/export?format=csv&gid=0"
        browser.goto(sheet + "/edit?gid=5#gid=5")
        assert browser.sheet_cells() is None and SHEET_CELLS not in browser.read_text()   # no access: as before
    finally:
        browser._context.unroute(sheet + "/**")


def test_element_names_stay_the_same_when_the_page_scrolls(browser, site_url):
    """Local 9 Dec (Google Form): names were given again on every look from the top of the screen, so after a scroll
    "e36" was "Not Comfortable" and one step later "CANDA"; the agent clicked the wrong options."""
    browser.goto(site_url + "/index.html")
    browser.page.evaluate("""() => { const box = document.createElement('div');
        for (let i = 0; i < 60; i++) { const b = document.createElement('button'); b.textContent = 'Option ' + i;
            b.style.display = 'block'; b.style.height = '60px'; box.appendChild(b); }
        document.body.appendChild(box); }""")
    first = browser.snapshot()
    name_of = lambda snap: {r: e["name"] for r, e in snap.refs.items()}
    before = name_of(first)
    browser.page.evaluate("() => window.scrollTo(0, document.body.scrollHeight / 2)")
    after = name_of(browser.snapshot())
    same = [r for r in before if r in after]
    assert same and all(before[r] == after[r] for r in same)   # a name never moves to another element
    # A new element gets a new name, never an old one.
    browser.page.evaluate("() => { const b = document.createElement('button'); b.textContent = 'Brand new';"
                          " document.body.prepend(b); window.scrollTo(0, 0); }")
    again = name_of(browser.snapshot())
    new = [r for r, n in again.items() if n == "Brand new"]
    assert new and new[0] not in before


def test_the_element_the_agent_acts_on_is_brought_to_the_middle_of_the_screen(browser, site_url):
    """User 9 Dec (hosted): the live picture did not show what the agent ticked; the boxes were at the screen's edge
    or below it. Now the element is brought to the middle before the agent clicks or types."""
    browser.goto(site_url + "/index.html")
    browser.page.evaluate("""() => { const box = document.createElement('div');
        for (let i = 0; i < 60; i++) { const b = document.createElement('button'); b.textContent = 'Option ' + i;
            b.style.display = 'block'; b.style.height = '60px'; box.appendChild(b); }
        document.body.appendChild(box); window.scrollTo(0, 0); }""")
    snap = browser.snapshot()
    ref = next(r for r, e in snap.refs.items() if e.get("name") == "Option 40")
    browser.click(ref)
    top, h = browser.page.evaluate(f"""() => [document.querySelector('[data-wa-ref="{ref}"]').getBoundingClientRect()
                                           .top, window.innerHeight]""")
    assert h * 0.15 <= top <= h * 0.85
