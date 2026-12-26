// Developer-only Canvas renderer for the docs homepage export; never shipped as runtime JS.
const source = new Image(),
  back = new Image();
const output = document.querySelector("#output"),
  g = output.getContext("2d");
// Coordinates stay in the SVG's original 1024-unit space, cropped to its 720-unit mark.
const clamp = (x) => Math.max(0, Math.min(1, x)),
  ease = (x) => ((x = clamp(x)), x * x * (3 - 2 * x)),
  ramp = (t, a, b) => ease((t - a) / (b - a)),
  windowed = (t, a, b, c, d) => ramp(t, a, b) * (1 - ramp(t, c, d)),
  bell = (x, w) => Math.exp((-x * x) / (w * w));
const body =
  "M168.5 222.5 311.5 134.5 512 264.5 712.5 134.5 855.5 222.5V741.5L735.5 809.5 599.5 719.5V589.5L512 643.5 424.5 589.5V719.5L288.5 809.5 168.5 741.5Z";
const wing =
  "M189 233 311 157 496 275 376 350 358 364 358 546 405 576 405 709 287.5 785 189 729 189 604 208 591 189 575Z";
function withClip(d, doit) {
  g.save();
  g.clip(typeof d == "string" ? new Path2D(d) : d);
  doit();
  g.restore();
}
function path(points) {
  const p = new Path2D();
  points.forEach(([x, y], i) => (i ? p.lineTo(x, y) : p.moveTo(x, y)));
  p.closePath();
  return p;
}
function paint(d, c, a = 1) {
  if (a < 0.001) return;
  g.save();
  g.globalAlpha *= clamp(a);
  g.fillStyle = c;
  g.fill(typeof d == "string" ? new Path2D(d) : d);
  g.restore();
}
function line(d, color, w, a = 1) {
  if (a < 0.001) return;
  g.save();
  g.globalAlpha *= clamp(a);
  g.lineJoin = "round";
  g.lineCap = "round";
  g.strokeStyle = color;
  g.lineWidth = w;
  g.stroke(typeof d == "string" ? new Path2D(d) : d);
  g.restore();
}
function glow(x, y, rx, ry, rgb, a, sharp = 0) {
  if (a < 0.001) return;
  g.save();
  g.translate(x, y);
  g.scale(rx, ry);
  const f = g.createRadialGradient(0, 0, 0, 0, 0, 1);
  for (const [k, b] of [
    [0, 1],
    [0.14, sharp ? 0.52 : 0.93],
    [0.4, sharp ? 0.14 : 0.59],
    [0.7, sharp ? 0.034 : 0.16],
    [1, 0],
  ])
    f.addColorStop(k, `rgba(${rgb},${b})`);
  g.globalAlpha *= clamp(a);
  g.fillStyle = f;
  g.fillRect(-1, -1, 2, 2);
  g.restore();
}
const gold = "255,174,60",
  sun = "255,237,160",
  ice = "117,243,255",
  white = "255,255,244";
function flash(x, y, a, len = 62) {
  if (a < 0.001) return;
  g.save();
  g.globalCompositeOperation = "screen";
  glow(x, y, 49, 49, gold, 0.66 * a, 1);
  glow(x, y, len, 4, white, 0.94 * a, 1);
  glow(x, y, 4, len * 0.68, white, 0.93 * a, 1);
  glow(x, y, 14, 14, white, a);
  g.restore();
}
function streak(x, y, angle, width, height, rgb, a) {
  if (a < 0.002) return;
  g.save();
  g.translate(x, y);
  g.rotate(angle);
  const f = g.createLinearGradient(-width, 0, width, 0);
  for (const [k, b] of [
    [0, 0],
    [0.25, 0.09],
    [0.43, 0.24],
    [0.51, 0.63],
    [0.52, 1],
    [0.55, 0.57],
    [0.72, 0.12],
    [1, 0],
  ])
    f.addColorStop(k, `rgba(${rgb},${b})`);
  g.globalAlpha *= clamp(a);
  g.fillStyle = f;
  g.fillRect(-width, -height, width * 2, height * 2);
  g.restore();
}
function mirror(fn) {
  for (let j = 0; j < 2; j++) {
    g.save();
    if (j) {
      g.translate(1024, 0);
      g.scale(-1, 1);
    }
    fn(j);
    g.restore();
  }
}
function drawBase(img) {
  g.drawImage(img, 152, 112, 720, 720);
}
function glints(t, offset, power) {
  mirror((j) => {
    let u = (t - offset - j * 0.115) / 1.8,
      bright = windowed(u, -0.02, 0.16, 0.74, 1) * power;
    if (bright < 0.002) return;
    g.globalCompositeOperation = "screen";
    withClip("M189 233 311 157 496 275 376 350Z", () => {
      streak(492 - u * 345, 255, 0.53, 81, 400, ice, 0.75 * bright);
      streak(538 - u * 345, 255, 0.53, 18, 400, white, 0.66 * bright);
    });
    withClip("M189 233 288 295 288 638 189 575Z", () => {
      streak(388 - 305 * u, 380, 0.26, 86, 400, ice, 0.44 * bright);
      streak(427 - 305 * u, 380, 0.26, 17, 400, ice, 0.28 * bright);
    });
    flash(310, 158, bell(u - 0.43, 0.065) * 0.77 * power, 50);
    withClip(wing, () => glow(211, 248, 88, 140, ice, 0.34 * bright));
  });
}
// Project the original glass faces, keeping the entrance and exit poses identical.
function mapFace(from, to, opacity = 1) {
  const [[a, b], [c, d], [e, f]] = from,
    [[x, y], [u, v], [w, z]] = to,
    det = (c - a) * (f - b) - (e - a) * (d - b);
  const A = ((u - x) * (f - b) - (w - x) * (d - b)) / det,
    B = ((v - y) * (f - b) - (z - y) * (d - b)) / det,
    C = ((w - x) * (c - a) - (u - x) * (e - a)) / det,
    D = ((z - y) * (c - a) - (v - y) * (e - a)) / det;
  g.save();
  g.globalAlpha *= opacity;
  g.transform(A, B, C, D, x - A * a - C * b, y - B * a - D * b);
  drawBase(source);
  g.restore();
}
function roomFace(a, b, h, k) {
  const blendIn = 4 * k * (1 - k);
  if (blendIn < 0.001) return;
  g.save();
  g.transform((b[0] - a[0]) / 154, (b[1] - a[1]) / 154, 0, h / 187, a[0], a[1]);
  const panel = "M24 26H130V156H24Z",
    depth = 1 - Math.abs(2 * k - 1),
    y = 131 - 6 * depth;
  withClip(panel, () => {
    const fill = g.createLinearGradient(0, 18, 0, 164);
    fill.addColorStop(0, "#efba65");
    fill.addColorStop(0.42, "#ffda80");
    fill.addColorStop(1, "#a26533");
    paint(panel, fill, blendIn);
    const x = 44 + 66 * k;
    glow(x, 64, 113, 104, sun, 0.99 * blendIn);
    glow(x, 53, 68, 67, white, 0.9 * blendIn);
    const left = 44 - 24 * k,
      right = 110 + 24 * (1 - k);
    paint(
      path([
        [24, 156],
        [left, y],
        [right, y],
        [130, 156],
      ]),
      "#ffed9d",
      0.58 * blendIn,
    );
    line(`M24 156L${left} ${y}H${right}L130 156`, "#fff9cf", 3, blendIn * 0.91);
    for (const i of [left, right])
      line(`M${i} 26V${y}`, "#fff4bd", 2.6, blendIn * 0.77);
    line(
      `M${left} ${y}L${right} ${y - 100 * (1 - 2 * k)}`,
      "#fff8bd",
      2.5,
      blendIn * Math.max(0, 1 - 3 * k),
    );
    line(
      `M${right} ${y}L${left} ${y - 100 * (2 * k - 1)}`,
      "#fff8bd",
      2.5,
      blendIn * Math.max(0, 3 * k - 2),
    );
  });
  line(panel, "#fff5cb", 1.75, 0.83 * blendIn);
  g.restore();
}
function cube(t, lift, theta, active) {
  const cy = 360 - 75 * lift,
    scale = 1 + 0.056 * lift,
    h = 187 * scale;
  const corners = [0, 1, 2, 3].map((i) => {
    const a = Math.PI * 0.5 * i + theta;
    return [512 + 154 * scale * Math.cos(a), cy + 95 * scale * Math.sin(a)];
  });
  const [R, F, L, B] = corners;
  const floor = ([x, y]) => [x, y + h];
  const light = bell(t - 2.04, 0.51),
    sweep = theta / (Math.PI / 2);
  const topP = path(corners);
  const hull = path([
    ...(theta < Math.PI / 4
      ? [L, B, R, floor(R), floor(F), floor(L)]
      : [F, L, B, floor(B), floor(R), floor(F)]),
  ]);
  paint(hull, "#143348");
  for (let i = 0; i < 4; i++) {
    const a = corners[(i + 1) % 4],
      b = corners[i],
      dx = b[0] - a[0];
    if (dx < 0.01) continue;
    const shape = path([a, b, floor(b), floor(a)]),
      to = [a, b, floor(a)];
    withClip(shape, () => {
      let k = clamp(((a[0] + b[0]) / 2 - 512) / 154 + 0.5);
      k = ease(k);
      if (k < 0.999)
        mapFace(
          [
            [359.5, 362],
            [511.5, 455],
            [359.5, 544],
          ],
          to,
        );
      if (k > 0.001)
        mapFace(
          [
            [512.5, 455],
            [664.5, 362],
            [512.5, 640],
          ],
          to,
          k > 0.999 ? 1 : k,
        );
      roomFace(a, b, h, k);
      g.globalCompositeOperation = "screen";
      glow(512, cy + 129, 123, 150, gold, 0.37 * lift);
      glow(512, cy + 130, 69, 81, white, 0.41 * light);
      streak(731 - sweep * 433, cy + 99, 0.33, 67, 360, white, 0.56 * lift);
    });
    line(shape, "#092d48", 1.8, 0.78 * lift);
    line(`M${a}L${b}`, "#fff6c8", 2, 0.72 * lift);
    line(`M${a}L${floor(a)}`, "#91e9ff", 1.7, 0.32 * lift);
  }
  withClip(topP, () => {
    const tex = [
        [664, 360],
        [512, 453.5],
        [360, 360],
      ],
      cross = ramp(sweep, 0.27, 0.73);
    if (cross < 1) mapFace(tex, [R, F, L]);
    if (cross > 0) mapFace(tex, [B, R, F], cross);
    const pane = path(
      corners.map(([x, y]) => [
        512 + (x - 512) * 0.704,
        cy + (y - cy) * 0.709 + 4,
      ]),
    );
    const coverage = windowed(sweep, 0.07, 0.32, 0.68, 0.93);
    withClip(pane, () => {
      paint(pane, "#e7ae5b", coverage);
      glow(512, cy + 37, 140, 133, sun, coverage);
      glow(512, cy + 42, 93, 90, white, coverage * 0.91);
      for (const [x, y] of corners) {
        if (y < cy)
          line(
            `M${512 + (x - 512) * 0.7} ${cy + (y - cy) * 0.703 + 4}v145`,
            "#fff2bc",
            3,
            coverage * 0.91 * clamp((cy - y) / 80),
          );
      }
    });
    line(pane, "#fff4c5", 3, coverage * 0.91);
    g.globalCompositeOperation = "screen";
    glow(512, cy + 38, 145, 103, sun, 0.38 * lift);
    streak(729 - 412 * sweep, cy, 0.63, 80, 480, white, 0.64 * lift);
  });
  line(topP, "#bdffff", 1.9, 0.61 * lift);
  const focus = theta < Math.PI / 4 ? F : R;
  g.save();
  g.globalCompositeOperation = "screen";
  glow(512, cy + 92, 138, 125, sun, 0.25 * active * lift);
  glow(512, cy + 98, 107, 96, white, 0.17 * light);
  g.restore();
  flash(
    focus[0],
    focus[1],
    0.72 * bell(t - 1.44, 0.21) + 0.95 * bell(t - 2.65, 0.22),
    80,
  );
}
function turn(t) {
  // Seconds: lift, turn by pi/2, seat, then let the roof and wing highlights fade.
  const lift = windowed(t, 0.46, 1.76, 2.23, 3.47),
    angle = Math.PI * 0.5 * ramp(t, 1.01, 3.025),
    active = windowed(t, 0.05, 0.88, 3.14, 4.4);
  if (lift < 0.0001) {
    drawBase(source);
  } else {
    withClip("M152 112H872V832H599.5V589.5L512 535 424.5 589.5V832H152Z", () =>
      drawBase(back),
    );
    withClip(
      "M358 361 512 266 666 361V547L599 590 512 535 425 590 358 547Z",
      () => {
        glow(512, 487, 166, 169, "0,12,30", 0.86 * lift);
        glow(512, 504, 144, 98, ice, 0.33 * lift);
        glow(512, 494, 104, 72, sun, 0.5 * lift);
      },
    );
    mirror(() => {
      withClip(wing, () => {
        g.globalCompositeOperation = "screen";
        glow(348, 455 - 127 * lift, 105, 180, gold, 0.68 * lift);
        glow(302, 626 - 257 * lift, 35, 122, sun, 0.74 * lift);
        glow(393, 294, 107, 83, sun, 0.45 * lift);
      });
    });
    cube(t, lift, angle, active);
    if (lift < 0.035) {
      g.save();
      g.globalAlpha = 1 - ease(lift / 0.035);
      drawBase(source);
      g.restore();
    }
  }
  if (t < 1.68 || t > 2.24) {
    const a =
      bell(t - 3.29, 0.37) + 0.55 * bell(t - 0.62, 0.31) * ramp(t, 0, 0.35);
    g.save();
    g.globalCompositeOperation = "screen";
    withClip(body, () => glow(512, 451 - 40 * lift, 217, 175, gold, 0.44 * a));
    flash(512, 454 - 70 * lift, 0.93 * a, 104);
    g.restore();
  }
  glints(t, 2.93, 0.9);
  mirror((j) => {
    const u = (t - 3.19 - j * 0.06) / 1.54,
      a = windowed(u, 0, 0.2, 0.74, 1);
    if (a < 0.001) return;
    withClip(wing, () => {
      g.globalCompositeOperation = "screen";
      glow(308, 364 + u * 390, 58, 140, sun, 0.77 * a);
      glow(277, 653, 103, 73, ice, 0.61 * bell(u - 0.75, 0.19));
      streak(380 - 120 * u, 672, 0.43, 46, 98, ice, 0.26 * a);
    });
  });
}

function renderQuarterTurn(milliseconds) {
  const size = output.width;
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, size, size);
  g.scale(size / 720, size / 720);
  g.translate(-152, -112);
  g.imageSmoothingQuality = "high";
  turn(milliseconds / 1000);
  return output.toDataURL("image/png").split(",")[1];
}
