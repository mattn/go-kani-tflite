// Package synth generates synthetic top-view crab images from per-species
// color distributions. There is no public photo dataset of matsuba vs
// benizuwai crabs, so the training data is synthesized: what the model
// actually learns is the color statistics that separate the two species.
//
// The color models describe raw (uncooked) crabs:
//
//   - 松葉ガニ (matsuba, male snow crab): dull brownish orange carapace
//   - ベニズワイガニ (benizuwai, red snow crab): vivid red even before boiling
package synth

import (
	"image"
	"image/color"
	"math"
	"math/rand"

	"github.com/mattn/go-kani-tflite/feature"
)

// Species labels. The output tensor of the model is indexed by these.
const (
	Matsuba   = 0
	Benizuwai = 1
	Classes   = 2
)

// Names maps a species label to its display name.
var Names = [Classes]string{"松葉ガニ", "ベニズワイガニ"}

// Size is the width and height of a generated image.
const Size = 64

type hsv struct{ h, s, v float64 }

// carapace samples the base body color of one individual.
func carapace(r *rand.Rand, species int) hsv {
	switch species {
	case Matsuba:
		return hsv{
			h: 15 + r.Float64()*25,
			s: 0.35 + r.Float64()*0.30,
			v: 0.30 + r.Float64()*0.40,
		}
	default: // Benizuwai
		return hsv{
			h: math.Mod(348+r.Float64()*24, 360),
			s: 0.55 + r.Float64()*0.40,
			v: 0.40 + r.Float64()*0.45,
		}
	}
}

// pixel jitters a base color per pixel and converts it to RGBA.
func pixel(r *rand.Rand, c hsv, jh, js, jv float64) color.RGBA {
	h := c.h + (r.Float64()*2-1)*jh
	s := clamp(c.s+(r.Float64()*2-1)*js, 0, 1)
	v := clamp(c.v+(r.Float64()*2-1)*jv, 0, 1)
	pr, pg, pb := feature.HSVToRGB(h, s, v)
	return color.RGBA{
		R: uint8(pr*255 + 0.5),
		G: uint8(pg*255 + 0.5),
		B: uint8(pb*255 + 0.5),
		A: 255,
	}
}

func clamp(v, lo, hi float64) float64 {
	return math.Min(math.Max(v, lo), hi)
}

// Generate draws one synthetic crab of the given species: a washed-out
// background (ice, tray, floor), eight legs, and an elliptic carapace, all
// under a random global lighting factor.
func Generate(r *rand.Rand, species int) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, Size, Size))

	// background: any hue, but low saturation so the feature extractor
	// (and any real photo background) filters it out the same way
	bg := hsv{h: r.Float64() * 360, s: r.Float64() * 0.15, v: 0.20 + r.Float64()*0.75}
	for y := 0; y < Size; y++ {
		for x := 0; x < Size; x++ {
			img.SetRGBA(x, y, pixel(r, bg, 3, 0.03, 0.05))
		}
	}

	body := carapace(r, species)
	body.v = clamp(body.v*(0.85+r.Float64()*0.30), 0, 1) // lighting

	cx := Size/2 + r.Float64()*12 - 6
	cy := Size/2 + r.Float64()*12 - 6
	rx := 14 + r.Float64()*10
	ry := 10 + r.Float64()*8

	// legs first so the carapace covers the joints
	for _, side := range []float64{-1, 1} {
		for _, deg := range []float64{-55, -20, 20, 55} {
			a := deg * math.Pi / 180
			dirX, dirY := side*math.Cos(a), math.Sin(a)
			length := 8 + r.Float64()*10
			leg := body
			for t := 0.0; t < length; t += 0.5 {
				x := int(cx + dirX*(rx*math.Abs(math.Cos(a))+t))
				y := int(cy + dirY*(ry*math.Abs(math.Sin(a))+t) + t*t*0.02)
				for dy := 0; dy < 2; dy++ {
					for dx := 0; dx < 2; dx++ {
						if image.Pt(x+dx, y+dy).In(img.Rect) {
							img.SetRGBA(x+dx, y+dy, pixel(r, leg, 6, 0.08, 0.10))
						}
					}
				}
			}
		}
	}

	for y := 0; y < Size; y++ {
		for x := 0; x < Size; x++ {
			dx := (float64(x) - cx) / rx
			dy := (float64(y) - cy) / ry
			if dx*dx+dy*dy <= 1 {
				img.SetRGBA(x, y, pixel(r, body, 6, 0.08, 0.10))
			}
		}
	}
	return img
}
