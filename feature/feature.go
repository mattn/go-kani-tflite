// Package feature extracts the color statistics the classifier runs on.
// Both training and inference go through Extract, so the model always sees
// features produced by the exact same code path.
package feature

import (
	"image"
	"math"
)

// Dim is the length of the feature vector.
const Dim = 6

type stats struct {
	n, r, g, b, s, cosH, sinH float64
}

func (st *stats) add(r, g, b, h, s float64) {
	st.n++
	st.r += r
	st.g += g
	st.b += b
	st.s += s
	rad := h * math.Pi / 180
	st.cosH += math.Cos(rad)
	st.sinH += math.Sin(rad)
}

func (st *stats) vector() [Dim]float64 {
	return [Dim]float64{
		st.r / st.n, st.g / st.n, st.b / st.n,
		st.s / st.n, st.cosH / st.n, st.sinH / st.n,
	}
}

// Extract computes the feature vector of an image: mean R/G/B, mean
// saturation, and the mean hue direction (cos, sin) of the pixels that look
// like they belong to the crab — saturated and not too dark, which drops
// typical backgrounds (ice, trays, concrete). When almost no pixel
// qualifies, the statistics of the whole image are used instead.
func Extract(img image.Image) [Dim]float64 {
	bounds := img.Bounds()
	stepX := max(1, bounds.Dx()/256)
	stepY := max(1, bounds.Dy()/256)

	var crab, all stats
	for y := bounds.Min.Y; y < bounds.Max.Y; y += stepY {
		for x := bounds.Min.X; x < bounds.Max.X; x += stepX {
			pr, pg, pb, _ := img.At(x, y).RGBA()
			r := float64(pr) / 65535
			g := float64(pg) / 65535
			b := float64(pb) / 65535
			h, s, v := RGBToHSV(r, g, b)
			all.add(r, g, b, h, s)
			if s >= 0.2 && v >= 0.15 {
				crab.add(r, g, b, h, s)
			}
		}
	}
	if crab.n < all.n/100 {
		crab = all
	}
	return crab.vector()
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

// HSVToRGB converts h in degrees and s, v in [0, 1] to r, g, b in [0, 1].
func HSVToRGB(h, s, v float64) (r, g, b float64) {
	h = math.Mod(math.Mod(h, 360)+360, 360)
	c := v * s
	x := c * (1 - math.Abs(math.Mod(h/60, 2)-1))
	m := v - c
	switch {
	case h < 60:
		r, g, b = c, x, 0
	case h < 120:
		r, g, b = x, c, 0
	case h < 180:
		r, g, b = 0, c, x
	case h < 240:
		r, g, b = 0, x, c
	case h < 300:
		r, g, b = x, 0, c
	default:
		r, g, b = c, 0, x
	}
	return r + m, g + m, b + m
}
