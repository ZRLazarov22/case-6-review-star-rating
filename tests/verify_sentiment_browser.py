import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

OUT = Path(__file__).resolve().parents[1] / 'sentiment_artifacts'


def load(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def main():
    base = 'http://127.0.0.1:8080'
    fixtures = load('deployment/golden_examples.json')['heldout']
    config = load('deployment/preprocessing.json')
    examples = load('independent_review_results.json')['examples']
    positive = max((item for item in examples if item['label'] == 1), key=lambda item: item['score'])
    uncertain = next((item for item in examples if item['ui_result'] == 'uncertain'), None)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='msedge')
        page = browser.new_page(viewport={'width': 1440, 'height': 1050}, device_scale_factor=1)
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        assert page.goto(base, wait_until='networkidle').ok
        expect(page.get_by_role('heading', name='Movie review sentiment')).to_be_visible()

        for item in fixtures:
            response = page.request.post(f'{base}/predict', data={'text': item['raw_text']})
            assert response.ok
            assert abs(response.json()['positive_score'] - item['expected_score']) <= 1e-4
        response = page.request.post(f'{base}/predict', data={'text': 17})
        assert response.status == 400 and response.json()['status'] == 'invalid'

        page.get_by_label('Your review').fill('Good film!')
        page.get_by_role('button', name='Analyze review').click()
        expect(page.get_by_text('More input needed')).to_be_visible(timeout=20000)
        page.get_by_role('button', name='Clear').click()
        expect(page.locator('#result')).to_be_hidden()

        if uncertain:
            page.get_by_label('Your review').fill(uncertain['text'])
            page.get_by_role('button', name='Analyze review').click()
            expect(page.get_by_text('Uncertain sentiment')).to_be_visible(timeout=20000)
            page.get_by_role('button', name='Clear').click()

        page.get_by_label('Your review').fill(positive['text'])
        page.get_by_role('button', name='Analyze review').click()
        expect(page.locator('#result')).to_be_visible(timeout=20000)
        expect(page.get_by_text('Positive sentiment', exact=True)).to_be_visible()
        expect(page.get_by_text(f"Positive score {positive['score']:.3f}")).to_be_visible()
        assert page.locator('textarea').get_attribute('maxlength') == str(config['input_quality']['max_characters'])
        page.screenshot(path=OUT / 'app_screenshot.png', full_page=True)
        page.get_by_text('View model architecture').click()
        image = page.get_by_role('img')
        expect(image).to_be_visible()
        page.wait_for_function("document.querySelector('details img').naturalWidth > 0")
        page.screenshot(path=OUT / 'app_about_screenshot.png', full_page=True)

        mobile = browser.new_page(viewport={'width': 390, 'height': 844})
        assert mobile.goto(base, wait_until='networkidle').ok
        assert mobile.evaluate('document.documentElement.scrollWidth === window.innerWidth')
        mobile.screenshot(path=OUT / 'app_mobile_screenshot.png', full_page=True)
        assert not errors, errors
        browser.close()
    result = {'local_url': base, 'endpoint_checks': 11 + int(uncertain is not None),
              'desktop_browser': 'Microsoft Edge headless', 'mobile_width': 390,
              'heldout_parity_checks': len(fixtures), 'uncertainty_ui_tested': uncertain is not None,
              'demo_positive_review': positive['text'],
              'demo_uncertain_review': uncertain['text'] if uncertain else None, 'page_errors': errors}
    (OUT / 'browser_verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'Browser and API checks passed at {base}')


if __name__ == '__main__':
    main()
