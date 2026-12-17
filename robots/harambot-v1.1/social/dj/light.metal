#include <metal_stdlib>
using namespace metal;
typedef float2 V;
typedef float3 F;
typedef float4 Q;
typedef texture2d<float, access::sample> Image;
typedef texture2d<float, access::write> Out;
typedef constant float *Cam;
constexpr sampler sm(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
constant float pi = 3.14159265359f;
constant F ct = F(-.65, 0, 1.05);
constant F pink = F(1., .017, .31), ice = F(.025, .75, 1.), violet = F(.33, .039, 1.),
           blue = F(.021, .17, 1.), amber = F(1., .30, .036);
inline F read3(Cam p, int k) { return F(p[k], p[k + 1], p[k + 2]); }
inline float S(float a, float b, float x) {
    float t = saturate((x - a) / (b - a));
    return t * t * (3. - 2. * t);
}
inline float sq(float x) { return x * x; }
inline float lum(F c) { return dot(c, F(.26, .64, .10)); }
inline float hi(F c) { return max(c.x, max(c.y, c.z)); }
inline float h1(float p) {
    p = fract(p * .1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}
inline float h2(V p) {
    F p3 = fract(p.xyx * F(.1031, .1030, .0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
inline float noise(V p) {
    V i = floor(p), u = fract(p);
    u *= u * (3. - 2. * u);
    return mix(mix(h2(i), h2(i + V(1, 0)), u.x), mix(h2(i + V(0, 1)), h2(i + 1.), u.x), u.y);
}
inline float fbm(V p) {
    float w = noise(p) * .52;
    p = V(.74 * p.x + .67 * p.y, .74 * p.y - .67 * p.x) * 2.12 + 9.4;
    return w + .26 * noise(p) + .14 * noise(p * 2.7) + .08 * noise(p * 6.2);
}
inline F ray(Cam p, V xy) {
    V v = (xy - V(216, 384)) / p[34];
    return normalize(read3(p, 3) * v.x + read3(p, 6) * v.y + read3(p, 9));
}
inline V project(Cam p, F x) {
    x -= read3(p, 0);
    return V(216, 384) + V(dot(x, read3(p, 3)), dot(x, read3(p, 6))) * p[34] / dot(x, read3(p, 9));
}
inline V glassuv(Cam p, V xy) {
    F r = F(xy, 1.);
    return V(dot(read3(p, 12), r), dot(read3(p, 15), r)) / dot(read3(p, 18), r);
}
inline float kick(float b) { return exp(-fract(b) * 5.1) * (1. - .75 * S(6.89, 7.1, b) * S(9., 8.87, b)); }
inline float eighth(float b) { return exp(-fract(b * 2.) * 5.); }
inline F gel(float h) {
    h = fract(h);
    if (h < .24)
        return mix(blue, ice, S(.0, .24, h));
    if (h < .51)
        return mix(ice, violet, S(.24, .51, h));
    if (h < .80)
        return mix(violet, pink, S(.51, .8, h));
    return mix(pink, blue, S(.8, 1., h));
}
inline F wall(V coord, float b, float motion) {
    float x = coord.x, y = coord.y;
    float k = kick(b);
    float hz = noise(V(floor(x * 3.1), b * 1.6));
    float n = h1(floor(x * 3.1));
    float val = clamp(.24 + hz * 1.62 + .52 * k + .36 * sin(x * 1.3 + b * 2.2) + .18 * motion, .16, 2.4);
    float lcd = S(.015, .048, y - .12) * S(.12, .08, fract(y * 8.) * .15) *
                S(.46, .395, abs(fract(x * 3.1) - .5)) * S(val + .025, val - .02, y);
    F color = gel(.123 * x + .065 * b + .06 * n);
    F wall = F(.0017, .0013, .008);
    float gap = abs(fract(x * .173 + .13) - .5);
    float dotgrid = 1. - S(.20, .33, length(fract(coord * 17.) - .5));
    float flow = .5 + .5 * cos(y * 2.3 + sin(x * 1.74 - b * .5) + b * .87);
    float back = pow(flow, 4.) * S(6.0, 2.7, y);
    wall += dotgrid * gel(x * .05 + .16 + b * .03) * (.009 + .17 * back) * (.4 + .56 * noise(coord * .85));
    wall += pow(saturate(1. - gap * 4.4), 6.) * F(.04, .023, .08);
    float t = abs(fract(x * .37) - .5);
    float strip = S(.019, .007, t) * S(.055, .105, abs(fract(y * .43 + .18) - .5)) * S(5.5, 2.3, y);
    float strip2 = S(.007, .001, abs(t - .035)) * S(4.5, 3.8, y);
    wall += gel(.34 * floor(x * .37) + .15 + .09 * b) * (.45 + .85 * flow) * (.86 * strip + .36 * strip2);
    wall += color * lcd * (.65 + .95 * n) * (.72 + .52 * k);
    float bay = abs(fract(x * .52) - .5);
    if (bay < .18 && y < .47) {
        float aperture = length(V((fract(x * 3.12) - .5) * .32, y - .28));
        float mod0 = .3 + .85 * sq(sin(x * 1.4 + b * 1.25));
        wall += F(1., .51, .19) * exp(-sq(aperture / .056)) * mod0 * (1. + 2.45 * k);
    }
    wall += color * .085 * S(val + .54, val - .25, y);
    // perimeter light batten
    float rail = abs(y - .075);
    wall += (color + .13) * 1.8 * exp(-rail * 52.);
    if (y > 3.) {
        float rib = abs(fract(y * .49 + x * .054) - .5);
        wall += gel(.6 + x * .052 + b * .05) * (.53 * exp(-rib * 140.) + .19 * exp(-abs(rib - .061) * 160.)) *
                S(3., 4.5, y);
    }
    return wall;
}
inline float outer(F ro, F d, float r) {
    V p = ro.xz - ct.xz;
    float B = dot(p, d.xz);
    float A = dot(d.xz, d.xz);
    return (sqrt(max(0., B * B - A * (dot(p, p) - r * r))) - B) / max(.001, A);
}
inline float posang(V q) { return atan2(q.x, q.y); }
inline V ring(float ang) { return V(sin(ang), cos(ang)); }
inline float aoBox(V p, V dim, float rad) { return exp(-max(0., length(max(abs(p) - dim, V(0.)))) / rad); }
inline F tile(V xz, float b, float k, float rough) {
    V q = V(.974 * xz.x - .226 * xz.y, .226 * xz.x + .974 * xz.y);
    q = (q + V(.344, .26)) * 1.65;
    V tc = floor(q);
    V u = abs(fract(q) - .5);
    float d = .5 - max(u.x, u.y);
    float h = h2(tc);
    float d0 = length((tc + V(.5, .5)) * .606 + V(.3, -1.3));
    float ph = b * .5 - .28 * d0;
    float chase = pow(max(0., cos(ph * 2. * pi)), 5.);
    float activity = h2(tc + floor(b * .5) * V(9., 13.));
    float prev = h2(tc + (floor(b * .5) - 1.) * V(9., 13.));
    float mass = mix(prev, activity, S(0., .20, fract(b * .5)));
    F color = gel(h * .66 - .04 * tc.x + b * .052);
    float on = S(.57, .94, mass) * (.32 + .68 * exp(-fract(b) * 2.25)) + .40 * chase;
    float border = S(.034, .009, d);
    float panel = .88 - .4 * u.x * u.x - .62 * u.y * u.y;
    float led = .95 + .05 * cos(q.x * 63.) * cos(q.y * 63.);
    float source = (.014 + .031 * h + .74 * on) * panel * led;
    float margin = S(.002, .021, d);
    F spec = F(.004, .004, .013) +
             margin * color * (source + border * (.38 + .80 * on) * (.36 + .62 * rough)) +
             margin * .13 * color * exp(-d * 11.);
    return spec * (.62 + .38 * rough);
}
inline F orb(F n, F v, float time, float b, float k, thread float &flash) {
    // silver square mirror tesserae
    float lon = atan2(n.z, n.x) + time * .58;
    float lat = acos(clamp(n.y, -1., 1.));
    float rr = pi / 28.;
    float A = floor(lat / rr);
    float la = (A + .5) * rr;
    float num = round(56. * sin(la));
    float angle = 2. * pi / num;
    float J = lon / angle;
    V uv = fract(V(J, lat / rr));
    float h = h2(V(floor(J), A));
    float th = (floor(J) + .5) * angle - time * .58;
    F nn = F(cos(th) * sin(la), cos(la), sin(th) * sin(la));
    nn = normalize(nn + (h - .5) * .043 + V(uv - .5).xyx * .008);
    F p = reflect(v, nn);
    float a = atan2(p.x, p.z);
    float seam = min(min(uv.x, 1. - uv.x), min(uv.y, 1. - uv.y));
    float coverage = S(.009, .058, seam);
    F col = (.017 + .049 * h) * F(.54, .65, 1.);
    float strip = pow(.5 + .5 * cos(16. * a + 1.93 * p.y + sin(2.4 * a)), 8.);
    float beams = pow(max(0., sin(7.81 * a + time * 1.2 + 1.9 * p.y)), 4.);
    F hue = gel(a * .39 + b * .056 + .16);
    col += hue * (strip * (.19 + 1.03 * k) + .32 * beams);
    col += (.024 + .28 * h) * hue * (1. - S(.05, .4, abs(p.y)));
    col += F(.54, .75, 1.) * pow(max(0., p.y * .5 + .5), 9.) * .58;
    col += mix(F(.14, .37, 1.), F(1., .10, .33), S(-1., 1., n.x)) * pow(1. - saturate(-dot(n, v)), 2.) * 1.5;
    float spark = pow(h, 25.) * pow(.5 + .5 * sin(time * 3.6 + th * 13. + la * 7.), 2.) * (.46 + .76 * k);
    float swath = exp(-40. * sq(n.y + n.x * .43 + .23)) * exp(-.4 * sq(n.x + .42));
    col += (F(.7, .82, 1.) + hue * .56) * (spark * 8.6 + swath * pow(h, 5.) * 2.7);
    flash = spark;
    return (col * coverage + F(.006, .009, .023) * (1. - coverage));
}
inline F headColor(int j, float b, float h) {
    float turn = .5 + .5 * sin(b * .55 + j * 4.118);
    F a = (j % 3 == 0) ? pink : ((j % 3) == 1 ? ice : violet);
    F c = gel(.066 * b + h * .83 + .37);
    a = mix(a, c, .21 + .52 * turn);
    if ((j + 1) % 7 == 0)
        a = mix(a, F(1., .32, .055), .83);
    return a;
}
inline F beams(F ro, F d, float dist, float time, float b, float k, float haze, float mirrored,
               thread F &floorLight) {
    F col = 0.;
    F glows = 0.;
    float sweep = time * .98;
    float drop = S(7., 8.95, b) * S(10.21, 9., b);
    for (int j = 0; j < 20; j++) {
        bool low = j >= 10;
        float idx = float(j % 10);
        float h = h1(idx * 6.27 + float(j) * .731 + 2.);
        float a = -1.99 + idx * .433 + (low ? .22 : 0.);
        V side = ring(a);
        float r = low ? 6.25 : 6.42;
        F loc = F(side.x * r, low ? -.23 : -5.22 - .61 * cos(idx * 2.15), side.y * r) + ct;
        V turn = ring(a + pi + .85 * sin(sweep * 1.33 + idx * .99 + float(low) * 1.67));
        F axis = normalize(F(
            turn.x, low ? -1.35 + .59 * cos(idx + time) : .82 + .31 * sin(sweep * 1.64 + idx * 1.9), turn.y));
        F l = loc - ro;
        float t = dot(d, l);
        if (t < .001)
            continue;
        float fwd = dot(d, axis), denom = max(1. - fwd * fwd, .001);
        float y = (t * fwd - dot(l, axis)) / denom;
        float x = t + fwd * y;
        float width = (low ? .045 : .073) + max(y, 0.) * (low ? .047 : .079);
        F delta = (x * d - l) - axis * y;
        float d2 = dot(delta, delta) / sq(width);
        float power = (.56 + .48 * sq(sin(time * 2.12 + idx * 2.84))) * (.49 + .57 * k + .54 * drop);
        F color = headColor(j, b, h) * power;
        if (y > -.19 && x < dist + width * 2.2 && x > .1 && d2 < 14.) {
            float edge = S(-.14, .11, y) * S(dist + width * 2.15, dist - width * .1, x);
            float fall = S(0., 2.8, x) / (1. + .33 * y + .057 * y * y);
            float beam = exp(-d2 * .9) * (.38 + .29 * haze) + exp(-d2 * 4.1) * .27 + .34 * S(1.02, .37, d2);
            float ratio = .90 + min(1.6, .37 * rsqrt(denom));
            col += color * (low ? .49 : .92) * beam * fall * edge * ratio;
        }
        F dd = d * t - l;
        float dp = dot(dd, dd);
        if (dp < 5.4 && t < dist + .1) {
            float size = low ? .088 : .124;
            float lamp = sq(size) / max(.00002, dp);
            float flare = min(1., lamp);
            float iris = exp(-dp / sq(size) * 1.25);
            float outer = pow(flare, .76);
            float cross = exp(-abs(dd.y) * 64.) * exp(-sqrt(dp) * 1.2);
            glows += color * (outer * .59 + .10 * exp(-dp * 1.35) + .17 * cross) + (color + .47) * iris * 5.;
        }
        if (mirrored > 0. && dp < 13.)
            floorLight += color * .084 * exp(-.42 * dp);
    }
    return (col * mix(.56, 1.46, haze) + glows);
}
inline F laser(F ro, F d, float dist, float time, float b, float k, float fog) {
    F ret = 0.;
    for (int j = 0; j < 5; j++) {
        float a = -1.52 + float(j) * .82;
        V v = ring(a);
        F q = ct + F(v.x * 6.1, -.97 - .7 * (j % 2), v.y * 6.1);
        F central = normalize(F(-v.x, -.75 + .41 * cos(time * 1.75 + float(j)), -v.y));
        F axis = normalize(cross(central, F(0, 1, 0)));
        float spin = .54 * sin(1.84 * time + float(j) * 2.1);
        F u = axis * cos(spin) + cross(central, axis) * sin(spin);
        F n = cross(central, u);
        float c = dot(n, d);
        if (abs(c) < .001)
            continue;
        float t = dot(n, q - ro) / c;
        if (t < .5 || t > dist)
            continue;
        F l = ro + d * t - q;
        float s = dot(l, central);
        if (s < 0. || s > 10.)
            continue;
        float m = dot(l, u) / s;
        if (abs(m) > .7)
            continue;
        float tt = m / .133;
        float r = abs(tt - round(tt));
        float width = clamp(.017 + .017 / (.22 + s * .64), .018, .14);
        float fan = exp(-sq(r / width)) + .103 * exp(-sq(r / (width * 4.1))) + .035;
        float a0 = S(0., .87, s) * S(10., 3., s) * S(.68, .56, abs(m));
        F color = j % 2 == 0 ? mix(ice, F(.04, 1., .65), .37) : mix(pink, F(.6, .073, 1.), .26);
        ret += color * fan * a0 * (.18 + .82 * sq(.5 + .5 * sin(time * 1.6 + j * 2.1))) * (.48 + k * .37) *
               (.57 + fog * .8);
    }
    return ret;
}
inline F particles(F d, float tm, float b) {
    V coord = V(atan2(d.x, d.z), asin(d.y));
    F sum = 0.;
    for (int k = 0; k < 4; k++) {
        V p = coord * float(13 + 9 * k) + V(.12 * tm * (k + 1), -.29 * tm * (k + 1)) + float(k) * 13.17;
        V a = floor(p);
        float h = h2(a);
        if (h < .56)
            continue;
        V pos = fract(p) - .5 - .24 * sin(V(h * 71. + tm * .9 + k * .41, h * 349. + tm));
        float s = dot(pos, pos);
        float radius = mix(.013, .073, h1(h * 42.));
        float z = exp(-s / sq(radius));
        sum += gel(h * 6. + .47) * (.37 + .35 * sin(h * 63. + tm * 1.7)) * z * (k > 1 ? .66 : .43);
    }
    return sum;
}
kernel void club(Out result [[texture(0)]], Image src [[texture(1)]], Image mask [[texture(2)]],
                 Cam c [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
    V wh = V(result.get_width(), result.get_height());
    V uv = (V(id) + .5) / wh;
    V xy = uv * V(432, 768);
    F ro = read3(c, 0), d = ray(c, xy);
    float tm = c[36] / 60.;
    float b = tm * 2.;
    float k = kick(b);
    float dist = outer(ro, d, 8.55);
    float ground = -ro.y / max(d.y, .00001);
    bool floorHit = ground < dist;
    float view = posang(d.xz);
    float mist =
        fbm(V(view * 5. - tm * .21, d.y * 5.2 + .22 * tm) + fbm(V(view * 7.7, d.y * 7.6 + tm * .31)) * .79);
    float cloud = mist * mist;
    float turn = sin(.71 * b);
    F chrom = gel(.49 + .17 * sin(view * 3.1 + tm * .64) + .041 * b);
    F col = (chrom + .04) * (.012 + .090 * cloud) + F(.002, .001, .006);
    float blur = 1.86;
    float orbDepth = 100.;
    F norm = 0.;
    F center = F(-2.51, -5.24, 5.25);
    F ballv = ro - center;
    float radius = .872;
    float u = -dot(ballv, d);
    float discr = u * u - dot(ballv, ballv) + radius * radius;
    if (discr > 0. && u > 0.) {
        orbDepth = u - sqrt(discr);
        norm = (ballv + d * orbDepth) / radius;
    }
    float skyDist = min(ground, dist);
    if (orbDepth < skyDist) {
        float flash = 0.;
        F ball = orb(norm, d, tm, b, k, flash);
        col = ball + .24 * col;
        blur = .54;
        skyDist = orbDepth;
    } else if (!floorHit) {
        F p = ro + d * dist - ct;
        V coord = V(posang(p.xz) * 8.55, -p.y);
        F stage = wall(coord, b, turn);
        col += stage * (.34 + .20 * mist);
        col += gel(.35 + coord.x * .12 + b * .045) * .064 * exp(-abs(coord.y - 1.6) * .8);
        float rod = length(ballv.xz + d.xz * (center.z - ro.z) / d.z);
        if (rod < .018 && ro.y + d.y * (center.z - ro.z) / d.z < center.y)
            col *= .25;
        float hot = abs(length(ballv + d * u) - radius);
        col += F(.35, .52, 1.) * .055 * exp(-hot * 4.) * (u > 0. ? 1. : 0.);
    } else {
        F inter = ro + ground * d;
        V pt = inter.xz;
        float rough = fbm(pt * 5.4);
        V v = V(noise(pt * 21.), noise(pt * 36.1 + 4.)) - .5;
        float scrape = noise(pt * V(110., 1.4)) * noise(pt * V(4., 62.));
        F refl = normalize(F(d.x, -d.y, d.z) + F(v.x, v.y, 0.) * (.018 + .056 * rough) +
                           F(.001, scrape * .023, 0.));
        float rd = outer(inter, refl, 8.55);
        F hit = inter + rd * refl - ct;
        F env = wall(V(posang(hit.xz) * 8.55, -hit.y), b, turn);
        float ao1 = aoBox(pt - V(.0, 1.02), V(.54, 1.06), .38);
        float ao2 = aoBox(pt - V(-1.28, .97), V(.58, .68), .34);
        float ao3 = aoBox(pt - V(-1.27, .13), V(.28, .11), .18);
        float aoc = max(ao1, max(ao2, ao3));
        float ao = 1. - .985 * aoc;
        V qc = pt - V(-.63, 1.);
        float local = exp(-.51 * dot(qc, qc));
        float fres = pow(max(0., 1. - d.y), 3.);
        F bounce = 0.;
        F light = beams(inter, refl, rd, tm, b, k, mist, 1., bounce);
        F fl = tile(pt, b, k, rough);
        float far = S(2.4, 7., length(qc));
        fl *= .91 - .68 * far;
        fl += .017 * chrom + .022 * noise(pt * 23.) * chrom;
        float roughness = (.44 + .56 * rough + .21 * scrape);
        fl += ((env * .27 + light * .64 + bounce) * (.185 + .76 * fres) * roughness);
        // moving broken pin spots thrown by the rotating mirror
        V tr = (pt + V(.34 * tm, .53 * tm)) * 2.4;
        float sap = h2(floor(tr));
        float spots = exp(-86. * dot(fract(tr) - .5, fract(tr) - .5)) * pow(sap, 3.);
        fl += gel(.33 + .47 * sap + .04 * b) * spots * .35 * (.42 + .38 * k);
        // short imperfect reflection at contact
        float a = length(qc);
        if (a < 3.6) {
            float ry = clamp(length(qc) * .71 - .68, .0, 1.3);
            F base = F(pt.x, 0., pt.y) - F(d.x, 0., d.z) * (-1.) * (ry / max(.22, 1. - d.y));
            V vu = project(c, base);
            V uvv = (2. * vu - xy) / V(432, 768) + v * .014;
            if (all(uvv > 0.) && all(uvv < 1.)) {
                F tex = src.sample(sm, uvv, level(4.5)).rgb;
                float alpha = mask.sample(sm, uvv, level(3.2)).r;
                fl = mix(fl, tex * tex * F(.26, .12, .17) + .08 * fl,
                         .48 * alpha * S(2.92, 1.4, a) *
                             S(.0, .13, min(min(uvv.x, uvv.y), min(1. - uvv.x, 1. - uvv.y))));
            }
        }
        col = (fl * ao + .0008 + chrom * .006 * local) * (1. - .33 * local) + far * .009 * chrom;
        blur = .25 + 1.69 * pow(S(.89, 5.3, length(qc)), 1.56) + .6 * sq(S(570., 770., xy.y));
    }
    F dummy = 0.;
    F stage = beams(ro, d, skyDist, tm, b, k, mist, 0., dummy);
    F las = laser(ro, d, skyDist, tm, b, k, mist);
    float unitDist = length((ro - ct).xz);
    float attenuation = S(unitDist - 3.1, unitDist + 1.4, skyDist);
    float room = mix(.11, .94, attenuation);
    col += (stage * room + las * (.51 + .52 * attenuation)) * (orbDepth < 99. ? .057 : 1.);
    col += particles(d, tm, b) * .53;
    col += chrom * (.09 + .35 * cloud) * (.008 + .017 * k);
    result.write(Q(col, blur), id);
}
inline F insertDisplay(Image screen, Image src, Cam c, V xy, V uv, F orig, F cool, float n) {
    V v = glassuv(c, xy);
    V inset = V(.020, .029);
    V scale = V(.958, .901);
    V p = (v - inset) / scale;
    if (any(p < -.004) || any(p > 1.004))
        return orig;
    V size = V(1440., 900.);
    V dx = (glassuv(c, xy + V(432. / c[37], 0)) - v) / scale;
    V dy = (glassuv(c, xy + V(0, 768. / c[38])) - v) / scale;
    V q = (abs(p - .5) - .5) * size + V(14.);
    float edge = length(max(q, V(0.))) - 14.;
    float fp = max(length(dx * size), length(dy * size));
    float a = S(.61 * fp, -.61 * fp, edge);
    float lod = max(.02, log2(max(.05, fp)) - .40);
    F ui = screen.sample(sm, p, level(lod)).rgb;
    F tex = ui * ui * F(1.0, 1.12, 1.29) * 1.17;
    F old = src.sample(sm, uv, level(.2)).rgb;
    float gain = 1. - .21 * sq(abs(p.x - .48) * 2.);
    tex = tex * gain + F(.002, .003, .011) + old * old * F(.035, .036, .08);
    float glare = exp(-sq((p.x + .41 * p.y - .05 - .04 * sin(n / 32.)) / .18));
    tex += cool * glare * .018;
    return mix(orig, tex, a);
}
inline F mirrorGlints(F ro, F d, float tm, float b) {
    F center = F(-2.51, -5.24, 5.25);
    F ballv = ro - center;
    float radius = .872;
    float u = -dot(ballv, d);
    float sd = length(ballv + d * u);
    if (sd > 1.91 || u < .1)
        return F(0.);
    F front = normalize(ballv);
    F x = normalize(cross(front, F(0, 1, 0)));
    F y = cross(x, front);
    V p = V(dot(ballv + d * u, x), dot(ballv + d * u, y)) / radius;
    F shine = 0.;
    for (int i = 0; i < 8; i++) {
        float t = b * .5 + float(i) * .27;
        float life = pow(max(0., sin(fract(t) * pi)), 10.);
        float ang = float(i) * 2.399 + .78 * floor(t);
        float r = .31 + .55 * h1(ang + .044);
        V a = r * V(cos(ang), sin(ang));
        a.x += .45 * (fract(t) - .5);
        V off = p - a;
        float theta = .29 + .21 * tm;
        off = V(off.x * cos(theta) + off.y * sin(theta), off.y * cos(theta) - off.x * sin(theta));
        float l = length(off);
        float bloom = exp(-6.3 * l) * .54 + exp(-780. * l * l) * 3.1;
        float ray = exp(-abs(off.x) * 121. - abs(off.y) * 5.7) + exp(-abs(off.y) * 138. - abs(off.x) * 4.8);
        shine += (F(.66, .83, 1.) + gel(.28 * float(i)) * .5) * (bloom + ray * 1.36) * life;
    }
    return shine;
}
kernel void composite(Out result [[texture(0)]], Image env [[texture(1)]], Image src [[texture(2)]],
                      Image mask [[texture(3)]], Image screen [[texture(4)]], Cam c [[buffer(0)]],
                      uint2 id [[thread_position_in_grid]]) {
    V uv = (V(id) + .5) / V(result.get_width(), result.get_height());
    V xy = uv * V(432, 768);
    float tm = c[36] / 60., b = tm * 2., k = kick(b);
    F d = ray(c, xy);
    float lod = env.sample(sm, uv, level(0.)).w;
    float bk = max(0., log2(float(env.get_width()) / 864.));
    F world = env.sample(sm, uv, level(bk + lod)).rgb;
    float nearHero = exp(-dot((xy - V(c[21] + 22. * c[23], c[22] + 67. * c[23])) / (163. * c[23]),
                              (xy - V(c[21] + 22. * c[23], c[22] + 67. * c[23])) / (163. * c[23])));
    world *= 1. - .48 * nearHero;
    world += mirrorGlints(read3(c, 0), d, tm, b);
    // soft camera movement on background
    F deltaD = ray(c + 40, xy) - d;
    V motion = V(dot(deltaD, read3(c, 3)), dot(deltaD, read3(c, 6))) * c[34] / V(432., 768.);
    float an = length(motion) * 110.;
    if (an > .35) {
        F av = F(0.);
        for (int j = -2; j <= 2; j++) {
            V pos = uv + motion * float(j) * .093;
            av += env.sample(sm, pos, level(bk + lod)).rgb;
        }
        world = mix(world, av * .2 * (1. - .48 * nearHero), .63 * S(.35, 2.4, an));
    }
    world *= mix(F(.74, .67, .91), F(.72, .79, .92), .5 + .5 * sin(tm * 1.42));
    Q m = mask.sample(sm, uv, level(0.));
    float alpha = m.x, hero = m.y, mac = m.z;
    F tex = src.sample(sm, uv, level(0.)).rgb;
    float luma = lum(tex);
    float matte = mask.sample(sm, uv, level(2.45)).r;
    V r = V(2.4 / 864., 0.);
    float xx = mask.sample(sm, uv + r, level(1.)).r - mask.sample(sm, uv - r, level(1.)).r;
    float yy =
        mask.sample(sm, uv + r.yx * .5625, level(1.)).r - mask.sample(sm, uv - r.yx * .5625, level(1.)).r;
    V local = (xy - V(c[21], c[22])) / c[23];
    float night = S(265., 355., c[36]);
    float warm = saturate((tex.x - tex.z) * 3.2) * S(.21, .56, tex.y);
    float mech = hero * (1. - S(.65, .97, mac));
    float s1 = sin(tm * 2.35 + .9);
    F left = mix(ice, blue, .33 + .29 * sin(tm * 1.45));
    F right = mix(pink, violet, .47 + .41 * cos(tm * 1.68));
    float swap = S(.32, .89, sin(tm * 1.71 + 3.));
    F rimL = mix(left, right, swap);
    F rimR = mix(right, left, swap);
    F flood = mix(rimL, rimR, S(.04, .96, uv.x + .18 * s1));
    float swash = pow(max(0., cos((xy.x - .38 * xy.y) * .014 + 1.35 * b)), 5.);
    float sweep = pow(max(0., cos((xy.x + .48 * xy.y) * .016 - 1.27 * b)), 9.);
    float dk = .239 + .24 * k + .042 * eighth(b);
    F cold = mix(F(.24, .21, .53), flood, .64);
    F light = cold * (dk + .30 * swash) + F(.045, .033, .09) + rimL * (.37 * sweep);
    F base = tex * tex;
    // edge decontamination for backlit components
    float fringe = S(.13, .46, 1. - m.w) * (1. - warm) * mech;
    base *= 1. - .3 * fringe;

    // neutral key through the animated side light
    F fg = base * (light + .042 + (.36 + .14 * warm + .094 * k) * mech);
    fg += .06 * tex * cold * (.29 + swash);
    fg += base * mech * F(.27, .12, .02) * warm;
    float face = S(174., 102., local.y) * S(142., 82., abs(local.x - 22.));
    fg += base * mech * face * F(.055, .078, .099);
    float deck = S(.24, .58, mac) * (1. - S(.72, .93, mac));
    F screenlight = F(.20, .43, 1.);
    fg += deck * base * (.19 + .23 * night) * screenlight + mac * F(.003, .004, .014);
    fg += deck * screenlight * (.026 + .036 * k) * night * (.23 + tex);
    // directional light wrap
    float turn = S(.04, .9, .51 + xx * 1.8);
    F edgeColor = mix(rimR, rimL, turn);
    float edge1 = max(0., alpha - m.w);
    float edge2 = max(0., alpha - matte);
    float edge3 = length(V(xx, yy));
    float weight = (.038 + .76 * mech + .32 * mac) * (.68 + .39 * k);
    fg += edgeColor * (.45 * edge1 + .27 * edge2 + .135 * edge3) * weight;
    F nb = env.sample(sm, uv, level(bk + 4.5)).rgb;
    fg += min(nb, F(1.8)) * edge1 * .25;
    // texture and coloured sheen on dark metal
    F soft = src.sample(sm, uv, level(log2(c[37] / 864.) + 2.55)).rgb;
    float edgeTex = max(0., luma - lum(soft));
    fg += edgeColor * edgeTex * .26 * (.32 + k + .44 * swash) * (.55 + mech) * (1. - warm * .78);
    fg += F(.002, .002, .006);
    if (c[36] >= 231.) {
        V duv = glassuv(c, xy);
        if (all(duv > 0.) && all(duv < 1.)) {
            fg = insertDisplay(screen, src, c, xy, uv, fg, ice, c[36]);
            if (duv.x > .022 && duv.x < .978 && duv.y > .029 && duv.y < .927)
                alpha = 1.;
        }
    }
    float a = S(.12, .90, alpha);
    F col = mix(world, fg, a);
    // fine sparse motes near the lens
    col += particles(d, tm + 46., b) * .14;
    col += min(nb, F(1.8)) * .017 + flood * .0021;
    result.write(Q(max(F(0.), col), 1.), id);
}
inline F film(F x) {
    // soft photochemical shoulder
    x *= 1.025;
    F high = max(x - .44, F(0.));
    return min(x, F(.44)) + high / (1. + high * 1.80);
}
kernel void finish(Out result [[texture(0)]], Image mid [[texture(1)]], Cam c [[buffer(0)]],
                   uint2 id [[thread_position_in_grid]]) {
    V uv = (V(id) + .5) / V(result.get_width(), result.get_height());
    float bk = log2(c[37] / 864.);
    F col = mid.sample(sm, uv, level(0.)).rgb;
    F glow = F(0.);
    for (int j = 1; j <= 7; j++) {
        float s = float(j) + bk;
        float r = exp2(s) * .47;
        V offset = V(r / c[37], r / c[38]);
        F blurred = mid.sample(sm, uv + offset, level(s)).rgb + mid.sample(sm, uv - offset, level(s)).rgb +
                    mid.sample(sm, uv + offset * V(1., -1.), level(s)).rgb +
                    mid.sample(sm, uv + offset * V(-1., 1.), level(s)).rgb;
        blurred *= .25;
        glow += blurred * (.023 + .152 * S(.10, .69, hi(blurred))) * (.69 + .31 * S(1., 4., float(j)));
    }
    float vig = saturate(1.075 - .392 * dot((uv - .5) * V(1.65, 1.65), (uv - .5) * V(1.65, 1.65)));
    F outp = (col + glow * .395) * vig;
    outp = film(outp);
    // soft colored toe with a cool bias
    outp = mix(F(lum(outp)), outp, 1.055);
    outp += F(.0007, .00045, .0019);
    outp = pow(max(F(.000001), outp), F(.47));
    outp = max(F(0.), (outp - .064) * 1.091);
    float grain = (h2(V(id) + c[36] * 3.67) - .5) * .017;
    outp += grain;
    result.write(Q(outp, 1.), id);
}
