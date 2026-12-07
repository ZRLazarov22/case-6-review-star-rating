import csv
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'rating_artifacts'
URL = 'http://127.0.0.1:8081'


def main():
    config = json.loads((OUT / 'rating_preprocessing.json').read_text(encoding='utf-8'))
    fixtures = config['golden_examples']
    packaged_scores = [e['continuous_score'] for e in fixtures]
    tests = [
        ({'data': '{', 'headers': {'Content-Type': 'application/json'}}, 400),
        ({'data': 'plain text', 'headers': {'Content-Type': 'text/plain'}}, 415),
        ({'data': '["invalid"]', 'headers': {'Content-Type': 'application/json'}}, 400),
        ({'data': {}}, 400),
        ({'data': {'review': 42}}, 400),
        ({'data': {'review': ' '}}, 400),
        ({'data': {'review': 'Good film!'}}, 400),
        ({'data': {'review': '!!!...'}}, 400),
        ({'data': {'review': 'kxqzz zpxmng fwvqr ywnqx vbqxp xqnmp'}}, 400),
        ({'data': {'review': 'a' * 50001}}, 400),
        ({'data': {'review': 'a' * 400010}}, 413),
    ]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='msedge')
        page = browser.new_page(viewport={'width': 1440, 'height': 980})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        assert page.goto(URL, wait_until='networkidle').ok
        expect(page.get_by_role('heading', name='What rating fits your review?')).to_be_visible()
        observed_scores = []
        for item in fixtures:
            response = page.request.post(f'{URL}/predict', data={'review': item['raw_review']})
            assert response.ok
            data = response.json()
            assert data['suggested_stars'] == item['displayed_stars']
            assert 'no labeled 5- or 6-star' in data['warning']
            assert ('expected_stars' in data) == config['classifier']
            observed_scores.append(data['continuous_score'])
        difference = max(abs(a - b) for a, b in zip(observed_scores, packaged_scores))
        assert difference <= 1e-5
        for arguments, expected in tests:
            response = page.request.post(f'{URL}/predict', **arguments)
            assert response.status == expected, (expected, response.status, response.text()[:300])
            assert response.json()['error']
        page.get_by_label('Your review').fill('Good film!')
        page.get_by_role('button', name='Suggest a rating').click()
        expect(page.get_by_role('status')).to_contain_text('at least 5 tokens')
        page.get_by_role('button', name='Clear').click()
        expect(page.locator('#result')).to_be_hidden()

        # A near-middle prediction exercises the warning on either supported output type.
        with (OUT / 'rating_predictions.csv').open(encoding='utf-8', newline='') as stream:
            middle = sorted((row for row in csv.DictReader(stream) if row['quality_eligible'] == 'True'),
                            key=lambda row: abs(float(row['continuous']) - 5.5))[:30]
        for candidate in middle:
            review = (ROOT / 'dataset' / candidate['path']).read_text(encoding='utf-8')
            response = page.request.post(f'{URL}/predict', data={'review': review})
            assert response.ok
            middle_result = response.json()
            if middle_result['uncertainty']['weak']:
                break
        else:
            raise AssertionError('No low-confidence fixture found among the 30 nearest to 5.5.')
        page.get_by_label('Your review').fill(review)
        page.get_by_role('button', name='Suggest a rating').click()
        expect(page.locator('#score')).to_have_text(str(middle_result['suggested_stars']))
        expect(page.locator('#warning')).to_contain_text('Choose or revise your own rating.')

        fixture = fixtures[-1]
        page.get_by_label('Your review').fill(fixture['raw_review'])
        page.get_by_role('button', name='Suggest a rating').click()
        expect(page.get_by_role('status')).to_have_text('Rating suggestion ready.')
        expect(page.locator('#score')).to_have_text(str(fixture['displayed_stars']))
        override = page.get_by_label('Your rating')
        expect(override).to_have_value(str(fixture['displayed_stars']))
        changed = '7' if fixture['displayed_stars'] != 7 else '8'
        override.select_option(changed)
        expect(override).to_have_value(changed)
        expect(page.locator('#score')).to_have_text(str(fixture['displayed_stars']))
        page.screenshot(path=OUT / 'rating_app_screenshot.png', full_page=True)
        page.locator('summary').click()
        image = page.get_by_role('img')
        expect(image).to_be_visible()
        image.scroll_into_view_if_needed()
        page.wait_for_function('document.querySelector("details img").naturalWidth > 0')
        page.screenshot(path=OUT / 'rating_app_about.png', full_page=True)

        mobile = browser.new_page(viewport={'width': 390, 'height': 844}, is_mobile=True, has_touch=True)
        assert mobile.goto(URL, wait_until='networkidle').ok
        assert mobile.evaluate('document.documentElement.scrollWidth === window.innerWidth')
        mobile.screenshot(path=OUT / 'rating_app_mobile.png', full_page=True)
        assert not errors, errors
        browser.close()
    result = {'local_url': URL, 'browser': 'Microsoft Edge headless', 'mobile_width': 390,
              'raw_review_parity_checks': len(fixtures), 'invalid_request_checks': len(tests),
              'max_flask_score_difference': difference, 'override_verified': True,
              'uncertainty_warning_shown': middle_result['uncertainty']['weak'], 'javascript_errors': errors}
    (OUT / 'rating_browser_verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
