import json
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright
from werkzeug.serving import make_server

from app import create_app

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def verify_api(app):
    rating_fixtures = load('rating_artifacts/rating_preprocessing.json')['golden_examples']
    sentiment_fixtures = load('sentiment_artifacts/deployment/golden_examples.json')['heldout']
    band = load('sentiment_artifacts/deployment/preprocessing.json')['uncertainty']
    with app.test_client() as client:
        assert client.get('/').status_code == 200
        assert client.get('/architecture.png').status_code == 200
        assert client.get('/architecture/textcnn.png').status_code == 200
        for fixture in rating_fixtures:
            payload = {'review': fixture['raw_review']}
            original = client.post('/predict', json=payload)
            explicit = client.post('/predict', json={**payload, 'model': 'C'})
            assert original.status_code == explicit.status_code == 200
            assert original.json == explicit.json
            assert abs(original.json['continuous_score'] - fixture['continuous_score']) < 1e-4
            assert original.json['suggested_stars'] == fixture['displayed_stars']
        for fixture in sentiment_fixtures:
            response = client.post('/predict', json={'review': fixture['raw_text'], 'model': 'textcnn'})
            assert response.status_code == 200, response.json
            result = response.json
            assert abs(result['positive_score'] - fixture['expected_score']) < 1e-4
            uncertain = band['lower'] <= result['positive_score'] <= band['upper']
            assert result['status'] == ('uncertain' if uncertain else 'ok')
            expected = None if uncertain else 'positive' if result['positive_score'] >= 0.5 else 'negative'
            assert result['sentiment'] == expected
            assert 'suggested_stars' not in result
        for model in ('C', 'textcnn'):
            for value in (None, 42, '', 'Good film!', '!!!', 'zxqzx ' * 20, 'a' * 50001):
                response = client.post('/predict', json={'review': value, 'model': model})
                assert response.status_code == 400 and response.json['error'], response.json
        for value in ('unknown', None, [], {}):
            response = client.post('/predict', json={'review': rating_fixtures[0]['raw_review'], 'model': value})
            assert response.status_code == 400 and response.json['error']
        assert client.post('/predict', data='{', content_type='application/json').status_code == 400
        assert client.post('/predict', data='text', content_type='text/plain').status_code == 415
        assert client.post('/predict', json=[]).status_code == 400
        assert client.post('/predict', json={'review': 'a' * 400010}).status_code == 413
    from app import MODELS
    with patch('app.MODELS', {'C': MODELS['C']}):
        fallback = create_app()
        with fallback.test_client() as client:
            assert [m['key'] for m in client.get('/models').json['models']] == ['C']
            assert client.post('/predict', json={'review': 'A wonderful movie with great acting.', 'model': 'textcnn'}).status_code == 400
    with patch.dict('os.environ', {'RATING_MODELS': 'textcnn'}):
        with create_app().test_client() as client:
            assert client.get('/models').json['default'] == 'textcnn'
    with create_app(ROOT / 'rating_artifacts/deployment').test_client() as client:
        assert client.get('/models').json['default'] == 'custom'
    from rating_app.inference import RatingPredictor
    rating = RatingPredictor(ROOT / 'rating_artifacts/deployment')
    text = rating_fixtures[0]['raw_review']
    before = rating.predict(text)
    star = str(before['suggested_stars'])
    rating.config['uncertainty']['historical_by_star'][star] = {'within_one': 0.01, 'count': 100}
    after = rating.predict(text)
    assert before['uncertainty'] == after['uncertainty'] and before['warning'] == after['warning']
    assert after['historical_reliability']['within_one'] == 0.01
    del rating.config['uncertainty']['historical_by_star']
    assert rating.predict(text)['historical_reliability'] is None
    print('API checks passed: parity, validation, configuration, historical metric independence.')


def verify_browser(base):
    examples = load('sentiment_artifacts/independent_review_results.json')['examples']
    uncertain = next(item for item in examples if item['ui_result'] == 'uncertain')
    text = load('rating_artifacts/rating_preprocessing.json')['golden_examples'][0]['raw_review']
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='msedge')
        errors = []
        page = browser.new_page(viewport={'width': 1440, 'height': 1100}, color_scheme='light')
        page.on('pageerror', lambda error: errors.append(str(error)))
        assert page.goto(base, wait_until='networkidle').ok
        assert page.locator('input[name=model]').count() == 2
        expect(page.locator('#result')).to_be_hidden()
        page.locator('#live').uncheck()
        review = page.get_by_label('Your review')
        review.fill(text)
        page.get_by_role('button', name='Suggest a rating').click()
        expect(page.locator('#rating-view')).to_be_visible(timeout=30000)
        expect(page.locator('#historical-reliability')).to_contain_text('validation reviews')
        expect(page.locator('#historical-reliability')).to_contain_text('not confidence in this review')
        page.get_by_label('Your rating').select_option('7')
        expect(page.get_by_label('Your rating')).to_have_value('7')
        page.screenshot(path=ROOT / 'rating_artifacts/model_choices_desktop.png', full_page=True)
        page.locator('input[value=textcnn]').check()
        expect(review).to_have_value(text)
        expect(page.locator('#sentiment-view')).to_be_visible(timeout=30000)
        expect(page.locator('#historical-reliability')).to_be_hidden()
        expect(page.get_by_label('Your rating')).to_be_hidden()
        review.fill(uncertain['text'])
        page.get_by_role('button', name='Suggest a rating').click()
        expect(page.locator('#verdict')).to_have_text('Mixed / unsure', timeout=30000)
        page.get_by_role('button', name='Clear', exact=True).click()
        expect(review).to_be_empty()
        expect(page.locator('input[value=textcnn]')).to_be_checked()
        expect(page.locator('#result')).to_be_hidden()
        page.locator('summary').click()
        page.wait_for_function("document.querySelector('#architecture').naturalWidth > 0")
        page.locator('input[value=C]').check()
        expect(page.locator('#architecture')).to_have_attribute('src', '/architecture/C.png')
        page.locator('#live').check()
        review.fill(text)
        expect(page.locator('#rating-view')).to_be_visible(timeout=30000)
        review.fill('Short')
        expect(page.locator('#result')).to_be_hidden()
        expect(page.get_by_role('button', name='Suggest a rating')).to_be_enabled()
        page.emulate_media(color_scheme='dark')
        assert page.evaluate("getComputedStyle(document.body).backgroundColor") == 'rgb(23, 21, 26)'
        page.screenshot(path=ROOT / 'rating_artifacts/model_choices_dark.png', full_page=True)
        for width in (390, 320):
            page.set_viewport_size({'width': width, 'height': 844})
            assert page.evaluate('document.documentElement.scrollWidth === window.innerWidth')
            review.fill(text)
            expect(page.locator('#rating-view')).to_be_visible(timeout=30000)
            assert page.evaluate('document.documentElement.scrollWidth === window.innerWidth')
            page.screenshot(path=ROOT / f'rating_artifacts/model_choices_mobile_{width}.png', full_page=True)
        assert not errors, errors
        browser.close()
    print('Browser checks passed: model switching, live/manual, historical subtitle, dark mode and mobile.')


def main():
    app = create_app()
    verify_api(app)
    server = make_server('127.0.0.1', 0, app, threaded=True)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        verify_browser(f'http://127.0.0.1:{server.server_port}')
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == '__main__':
    main()
