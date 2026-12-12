import test from 'node:test';
import assert from 'node:assert/strict';
import { zoneForCenter, summarizeDetections, shouldSpeak, COCO_LABELS } from '../src/navigation.js';

test('COCO label list contains 80 classes', () => {
  assert.equal(COCO_LABELS.length, 80);
});

test('image zones classify left, centre and right', () => {
  assert.equal(zoneForCenter(100, 640), 'left');
  assert.equal(zoneForCenter(320, 640), 'centre');
  assert.equal(zoneForCenter(550, 640), 'right');
});

test('summary includes detected labels and their image zones', () => {
  const detections = [
    { label: 'person', score: 0.9, box: [40, 50, 70, 180] },
    { label: 'chair', score: 0.8, box: [300, 100, 80, 100] },
    { label: 'car', score: 0.75, box: [500, 100, 100, 90] }
  ];
  const result = summarizeDetections(detections, 640);
  assert.equal(result.objectCount, 3);
  assert.equal(result.peopleCount, 1);
  assert.match(result.spoken, /person/i);
  assert.match(result.spoken, /chair.*centre/i);
  assert.match(result.spoken, /car.*right/i);
});

test('empty detections produce a cautious fallback message', () => {
  const result = summarizeDetections([], 640);
  assert.equal(result.objectCount, 0);
  assert.match(result.spoken, /could not identify/i);
  assert.match(result.spoken, /try another scan/i);
});

test('speech cooldown blocks repeated announcements', () => {
  assert.equal(shouldSpeak(10000, 2000, 7000), true);
  assert.equal(shouldSpeak(8000, 2000, 7000), false);
});
