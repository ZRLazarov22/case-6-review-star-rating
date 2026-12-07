const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const tf = require('@tensorflow/tfjs');

async function main() {
  const root = path.join(__dirname, '..', 'rating_artifacts');
  const web = process.argv[2] || path.join(root, 'review_star_rating', 'web');
  const manifest = JSON.parse(fs.readFileSync(path.join(web, 'model.json'), 'utf8'));
  const preprocessing = JSON.parse(fs.readFileSync(path.join(web, 'preprocessing.json'), 'utf8'));
  const specs = manifest.weightsManifest.flatMap(group => group.weights);
  const weights = Buffer.concat(manifest.weightsManifest.flatMap(
    group => group.paths.map(name => fs.readFileSync(path.join(web, name)))));
  await tf.setBackend('cpu');
  const model = await tf.loadGraphModel(tf.io.fromMemory({
    modelTopology: manifest.modelTopology,
    weightSpecs: specs,
    weightData: weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength),
    signature: manifest.signature,
  }));
  const {input, output} = preprocessing.test_examples;
  const dataset = tf.tensor(input, undefined, 'float32');
  const prediction = model.predict(dataset);
  const values = await prediction.array();
  const maxDifference = Math.max(...values.flatMap((row, i) => row.map(
    (value, j) => Math.abs(value - output[i][j]))));
  assert.ok(maxDifference <= 1e-5, `max output difference ${maxDifference}`);
  const maxFixtureDifference = Math.max(...values.flatMap((row, i) => row.map(
    (value, j) => Math.abs(value - preprocessing.golden_examples[i].output[j]))));
  assert.ok(maxFixtureDifference <= 1e-5, `max cached test difference ${maxFixtureDifference}`);
  const stars = values.map(row => {
    const score = preprocessing.classifier
      ? row.reduce((sum, p, i) => sum + p * preprocessing.observed_ratings[i], 0)
      : row[0];
    return Math.max(1, Math.min(10, Math.floor(score + 0.5)));
  });
  assert.deepEqual(stars, preprocessing.golden_examples.map(row => row.displayed_stars));
  fs.writeFileSync(path.join(root, 'rating_tfjs_status.json'), JSON.stringify({
    status: 'verified', archive: 'review_star_rating.zip', backend: tf.getBackend(),
    tfjs_version: tf.version.tfjs, fixture_count: values.length,
    max_difference: maxDifference, max_cached_test_difference: maxFixtureDifference, displayed_stars: stars,
  }, null, 2) + '\n');
  dataset.dispose();
  prediction.dispose();
  model.dispose();
  console.log(`TensorFlow.js maximum output difference ${maxDifference}`);
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
