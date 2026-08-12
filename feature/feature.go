// Package feature extracts the color statistics the classifier runs on.
// Both training and inference go through the same extraction code, so the
// model always sees features produced by the exact same code path.
package feature

import (
	"image"
	"math"
	"sort"
)

// Both crab species are warm-colored (red, orange, brown), so only pixels
// whose hue falls in the warm half of the circle, h ∈ [300°, 360°) ∪ [0°,
// 120°), count as crab pixels. Saturated cold-colored objects — blue
// coolers, green tarps, seaweed — are excluded by construction.
const (
	hueLo   = -60 // degrees, relative window start
	hueSpan = 180
)

// Bins is the number of hue histogram bins (15° each across the warm window).
const Bins = 12

// Dim is the length of the feature vector: a saturation-weighted hue
// histogram plus mean saturation and mean value of the crab pixels.
const Dim = Bins + 2

// Extract computes the feature vector of an image over the pixels that look
// like they belong to the crab — saturated and not too dark, which drops
// typical backgrounds (ice, trays, concrete). When almost no pixel
// qualifies, the whole image is used instead.
func Extract(img image.Image) [Dim]float64 {
	v, _ := ExtractAugmented(img, 0, 1, 1)
	return v
}

// ExtractAugmented is Extract with a global color jitter applied per pixel
// (hue shift in degrees, saturation and value scale factors), used during
// training to simulate white-balance and exposure variation. It also
// reports the fraction of sampled pixels that qualified as crab pixels.
func ExtractAugmented(img image.Image, hueShift, satScale, valScale float64) (vec [Dim]float64, coverage float64) {
	bounds := img.Bounds()
	stepX := max(1, bounds.Dx()/256)
	stepY := max(1, bounds.Dy()/256)

	cx := float64(bounds.Min.X+bounds.Max.X) / 2
	cy := float64(bounds.Min.Y+bounds.Max.Y) / 2

	var hist [Bins]float64
	var histW, sumS, sumV, n, total float64
	for y := bounds.Min.Y; y < bounds.Max.Y; y += stepY {
		for x := bounds.Min.X; x < bounds.Max.X; x += stepX {
			// crabs sit near the center of the frame far more often than
			// backgrounds do, so weigh pixels by a wide gaussian: ~1 in the
			// middle, ~0.14 in the corners
			dx := (float64(x) - cx) / (float64(bounds.Dx()) / 2)
			dy := (float64(y) - cy) / (float64(bounds.Dy()) / 2)
			wc := math.Exp(-(dx*dx + dy*dy))

			pr, pg, pb, _ := img.At(x, y).RGBA()
			h, s, v := RGBToHSV(float64(pr)/65535, float64(pg)/65535, float64(pb)/65535)
			h += hueShift
			s = math.Min(math.Max(s*satScale, 0), 1)
			v = math.Min(math.Max(v*valScale, 0), 1)
			total += wc
			warm, ok := warmHue(h)
			if !ok || s < 0.2 || v < 0.15 {
				continue
			}
			n += wc
			sumS += wc * s
			sumV += wc * v
			bin := min(int(warm*Bins/hueSpan), Bins-1)
			hist[bin] += wc * s
			histW += wc * s
		}
	}
	coverage = n / total

	if n == 0 {
		// nothing qualified: flat histogram, neutral stats
		for i := range hist {
			vec[i] = 1.0 / Bins
		}
		return vec, 0
	}
	for i := range hist {
		vec[i] = hist[i] / histW
	}
	vec[Bins] = sumS / n
	vec[Bins+1] = sumV / n
	return vec, coverage
}

// warmHue maps a hue in degrees into the warm window as an offset in
// [0, hueSpan), reporting whether the hue lies inside the window.
func warmHue(h float64) (float64, bool) {
	w := math.Mod(math.Mod(h-hueLo, 360)+360, 360)
	return w, w < hueSpan
}

// Segments finds regions that plausibly are crabs and returns their
// bounding rectangles in image coordinates, largest first.
//
// It uses hysteresis thresholding: a region must be seeded by vividly
// saturated warm pixels (a crab body) and then grows through moderately
// saturated warm pixels (shaded shell, joints). Merely warm, weakly
// saturated areas — skin, beige walls, wooden floors — cannot seed a
// region of their own; at most they attach to a real crab they touch.
// Regions smaller than 1% of the sampled grid are dropped, and an image
// with no vivid seeds at all yields no regions (the caller falls back to
// whole-image classification). Crabs that touch each other in the frame
// still merge into one region.
func Segments(img image.Image) []image.Rectangle {
	const (
		seedSat = 0.50
		growSat = 0.30
	)
	bounds := img.Bounds()
	stepX := max(1, bounds.Dx()/256)
	stepY := max(1, bounds.Dy()/256)
	gw := (bounds.Dx() + stepX - 1) / stepX
	gh := (bounds.Dy() + stepY - 1) / stepY

	mask := make([]bool, gw*gh) // growable
	seed := make([]bool, gw*gh)
	for gy := 0; gy < gh; gy++ {
		for gx := 0; gx < gw; gx++ {
			pr, pg, pb, _ := img.At(bounds.Min.X+gx*stepX, bounds.Min.Y+gy*stepY).RGBA()
			h, s, v := RGBToHSV(float64(pr)/65535, float64(pg)/65535, float64(pb)/65535)
			if _, warm := warmHue(h); warm && v >= 0.15 {
				mask[gy*gw+gx] = s >= growSat
				seed[gy*gw+gx] = s >= seedSat
			}
		}
	}

	// flood-fill 8-connected components, but only ones containing a seed
	type blob struct{ minX, minY, maxX, maxY, area int }
	var blobs []blob
	seen := make([]bool, gw*gh)
	var queue []int
	for start := range mask {
		if !seed[start] || seen[start] {
			continue
		}
		b := blob{minX: gw, minY: gh, maxX: -1, maxY: -1}
		queue = append(queue[:0], start)
		seen[start] = true
		for len(queue) > 0 {
			i := queue[len(queue)-1]
			queue = queue[:len(queue)-1]
			x, y := i%gw, i/gw
			b.minX, b.maxX = min(b.minX, x), max(b.maxX, x)
			b.minY, b.maxY = min(b.minY, y), max(b.maxY, y)
			b.area++
			for dy := -1; dy <= 1; dy++ {
				for dx := -1; dx <= 1; dx++ {
					nx, ny := x+dx, y+dy
					if nx < 0 || ny < 0 || nx >= gw || ny >= gh {
						continue
					}
					j := ny*gw + nx
					if mask[j] && !seen[j] {
						seen[j] = true
						queue = append(queue, j)
					}
				}
			}
		}
		blobs = append(blobs, b)
	}

	sort.Slice(blobs, func(i, j int) bool { return blobs[i].area > blobs[j].area })
	minArea := gw * gh * 3 / 200 // 1.5% of the frame
	var rects []image.Rectangle
	for _, b := range blobs {
		if b.area < minArea {
			continue
		}
		rects = append(rects, image.Rect(
			bounds.Min.X+b.minX*stepX, bounds.Min.Y+b.minY*stepY,
			min(bounds.Min.X+(b.maxX+1)*stepX, bounds.Max.X),
			min(bounds.Min.Y+(b.maxY+1)*stepY, bounds.Max.Y)))
	}
	return rects
}

// RGBToHSV converts r, g, b in [0, 1] to h in [0, 360) and s, v in [0, 1].
func RGBToHSV(r, g, b float64) (h, s, v float64) {
	maxv := math.Max(r, math.Max(g, b))
	minv := math.Min(r, math.Min(g, b))
	v = maxv
	d := maxv - minv
	if maxv > 0 {
		s = d / maxv
	}
	if d == 0 {
		return 0, s, v
	}
	switch maxv {
	case r:
		h = 60 * math.Mod((g-b)/d, 6)
	case g:
		h = 60 * ((b-r)/d + 2)
	default:
		h = 60 * ((r-g)/d + 4)
	}
	if h < 0 {
		h += 360
	}
	return h, s, v
}
