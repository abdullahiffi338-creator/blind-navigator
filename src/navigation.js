export const COCO_LABELS = [
  'person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball','kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair','couch','potted plant','bed','dining table','toilet','tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven','toaster','sink','refrigerator','book','clock','vase','scissors','teddy bear','hair drier','toothbrush'
];

export function zoneForCenter(x, width) {
  const ratio = x / Math.max(width, 1);
  if (ratio < 1 / 3) return 'left';
  if (ratio > 2 / 3) return 'right';
  return 'centre';
}

export function summarizeDetections(detections, width = 640) {
  const usable = detections.filter(d => d.score >= 0.35);
  const zones = { left: [], centre: [], right: [] };
  for (const d of usable) {
    const [x, , w] = d.box;
    zones[zoneForCenter(x + w / 2, width)].push(d);
  }
  const people = usable.filter(d => d.label === 'person');
  if (!usable.length) return { objectCount: 0, peopleCount: 0, spoken: 'I could not identify clear objects in the scene. Move carefully and try another scan.' };
  const clauses = [];
  const personZones = ['left', 'centre', 'right'].filter(z => zones[z].some(d => d.label === 'person'));
  if (personZones.length) clauses.push(`Person detected ${personZones.join(' and ')}`);
  for (const zone of ['left', 'centre', 'right']) {
    const labels = [...new Set(zones[zone].map(d => d.label).filter(x => x !== 'person'))].slice(0, 3);
    if (labels.length) clauses.push(`${labels.join(' and ')} ${zone}`);
  }
  return { objectCount: usable.length, peopleCount: people.length, spoken: clauses.join('. ') + '.' };
}
export function isTwoOpenPalms(hands) {
  return Array.isArray(hands) && hands.length === 2 && hands.every(h => h?.openPalm === true);
}
export function gestureReady(now, startedAt, holdMs = 900) {
  return startedAt !== null && now - startedAt >= holdMs;
}
export function shouldTriggerGesture(now, lastTriggerAt, cooldownMs = 4000) {
  return now - lastTriggerAt >= cooldownMs;
}