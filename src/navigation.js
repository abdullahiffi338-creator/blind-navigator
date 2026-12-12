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
  const byZone = { left: [], centre: [], right: [] };
  for (const d of usable) {
    const [x, , w] = d.box;
    const zone = zoneForCenter(x + w / 2, width);
    byZone[zone].push(d);
  }
  const describe = (zone) => {
    const unique = [...new Set(byZone[zone].map(d => d.label))];
    return unique.slice(0, 3);
  };
  const people = usable.filter(d => d.label === 'person');
  const parts = [];
  for (const zone of ['left', 'centre', 'right']) {
    const labels = describe(zone);
    if (labels.length) parts.push(`${zone}: ${labels.join(', ')}`);
  }
  const personZones = ['left', 'centre', 'right'].filter(zone => byZone[zone].some(d => d.label === 'person'));
  const clearer = ['left', 'centre', 'right'].filter(zone => byZone[zone].length === 0);
  let spoken;
  if (!usable.length) {
    spoken = 'I could not identify clear objects in the scene. Move carefully and try another scan.';
  } else {
    const clauses = [];
    if (personZones.length) clauses.push(`Person detected ${personZones.join(' and ')}`);
    for (const zone of ['left', 'centre', 'right']) {
      const labels = describe(zone).filter(label => label !== 'person');
      if (labels.length) clauses.push(`${labels.join(' and ')} ${zone}`);
    }
    if (clearer.length) clauses.push(`No recognised objects in the ${clearer.join(' and ')}`);
    spoken = clauses.join('. ') + '.';
  }
  return { byZone, peopleCount: people.length, objectCount: usable.length, spoken, zoneLabels: parts };
}

export function shouldSpeak(now, lastSpokenAt, cooldownMs = 7000) {
  return now - lastSpokenAt >= cooldownMs;
}
