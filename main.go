// Command go-kani-tflite classifies crab photos as 松葉ガニ (matsuba) or
// ベニズワイガニ (benizuwai) with the trained TensorFlow Lite model.
//
// When a photo contains several crabs placed apart, each connected region
// of crab-like pixels is classified separately. Touching crabs merge into
// one region and get one combined answer.
package main

import (
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	_ "image/png"
	"log"
	"os"
	"path/filepath"
	"strings"

	"github.com/mattn/go-tflite"

	"github.com/mattn/go-kani-tflite/feature"
)

// The model has three classes: the two species, and その他 for warm-colored
// regions that are not crabs at all (faces, hands, cardboard, wood). その他
// regions are counted but never framed.
var names = [3]string{"松葉ガニ", "ベニズワイガニ", "その他"}

const other = 2

// box colors per species: green = 松葉ガニ, blue = ベニズワイガニ (both
// chosen to contrast with the warm colors of any crab photo)
var boxColors = [3]color.RGBA{
	{R: 0, G: 190, B: 90, A: 255},
	{R: 40, G: 120, B: 255, A: 255},
	{}, // その他 is never drawn
}

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func loadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	return img, err
}

func classify(interpreter *tflite.Interpreter, img image.Image) (label int, prob float32) {
	v := feature.Extract(img)
	buf := make([]float32, feature.Dim)
	for i, x := range v {
		buf[i] = float32(x)
	}
	interpreter.GetInputTensor(0).CopyFromBuffer(&buf[0])
	if interpreter.Invoke() != tflite.OK {
		log.Fatal("cannot invoke interpreter")
	}
	p := interpreter.GetOutputTensor(0).Float32s()
	label = argmax(p)
	return label, p[label]
}

// judge classifies one region and sorts it into one of three buckets:
// confident crab (one species holds a clear plurality), uncertain crab
// (a species leads but weakly), or not a crab. The default 45% bar is
// tuned so that dull brown crabs which split their probability with
// その他 still pass, while every face region observed so far (≤40% for a
// species, or その他-led) stays out.
func judge(interpreter *tflite.Interpreter, img image.Image, rc image.Rectangle, minProb float64) (r result, confident bool) {
	label, prob := classify(interpreter, img)
	return result{rc: rc, label: label, prob: prob},
		label != other && float64(prob) >= minProb
}

// a classified region of one photo
type result struct {
	rc    image.Rectangle
	label int
	prob  float32
}

// font5x7 is a tiny bitmap font (5x7, bit 4 = leftmost column) for the
// region number and confidence drawn into -box output.
var font5x7 = map[rune][7]uint8{
	'0': {0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110},
	'1': {0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110},
	'2': {0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111},
	'3': {0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110},
	'4': {0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010},
	'5': {0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110},
	'6': {0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110},
	'7': {0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000},
	'8': {0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110},
	'9': {0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100},
	'.': {0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00110},
	'%': {0b11000, 0b11001, 0b00010, 0b00100, 0b01000, 0b10011, 0b00011},
	' ': {},
}

func fillRect(img *image.RGBA, rc image.Rectangle, col color.RGBA) {
	draw.Draw(img, rc.Intersect(img.Bounds()), image.NewUniform(col), image.Point{}, draw.Src)
}

func drawFrame(img *image.RGBA, rc image.Rectangle, col color.RGBA, t int) {
	rc = rc.Intersect(img.Bounds())
	fillRect(img, image.Rect(rc.Min.X, rc.Min.Y, rc.Max.X, rc.Min.Y+t), col)
	fillRect(img, image.Rect(rc.Min.X, rc.Max.Y-t, rc.Max.X, rc.Max.Y), col)
	fillRect(img, image.Rect(rc.Min.X, rc.Min.Y, rc.Min.X+t, rc.Max.Y), col)
	fillRect(img, image.Rect(rc.Max.X-t, rc.Min.Y, rc.Max.X, rc.Max.Y), col)
}

// textWidth returns the pixel width of text as drawString renders it:
// 8x8 Japanese glyphs advance 9 columns, 5x7 ASCII glyphs advance 6.
func textWidth(text string, scale int) int {
	w := 0
	for _, ch := range text {
		if _, ok := fontJP8x8[ch]; ok {
			w += 9 * scale
		} else {
			w += 6 * scale
		}
	}
	return w
}

func drawString(img *image.RGBA, x, y, scale int, text string, fg color.RGBA) {
	for _, ch := range text {
		if glyph, ok := fontJP8x8[ch]; ok {
			for gy, row := range glyph {
				for gx := 0; gx < 8; gx++ {
					if row&(0x80>>gx) != 0 {
						fillRect(img, image.Rect(
							x+gx*scale, y+gy*scale,
							x+(gx+1)*scale, y+(gy+1)*scale), fg)
					}
				}
			}
			x += 9 * scale
			continue
		}
		glyph := font5x7[ch]
		for gy, row := range glyph {
			for gx := 0; gx < 5; gx++ {
				if row&(1<<(4-gx)) != 0 {
					// +scale aligns the 7-row digits with the 8-row kana
					fillRect(img, image.Rect(
						x+gx*scale, y+(gy+1)*scale,
						x+(gx+1)*scale, y+(gy+2)*scale), fg)
				}
			}
		}
		x += 6 * scale
	}
}

// writeBoxed saves a copy of img with every classified region framed in its
// species color and tagged with its 1-based region number.
func writeBoxed(img image.Image, results []result, path string) error {
	canvas := image.NewRGBA(img.Bounds())
	draw.Draw(canvas, canvas.Bounds(), img, img.Bounds().Min, draw.Src)

	b := img.Bounds()
	t := max(2, min(b.Dx(), b.Dy())/200)
	for i, r := range results {
		col := boxColors[r.label]
		drawFrame(canvas, r.rc, col, t)
		scale := max(2, t/2)
		text := fmt.Sprintf("%d %.1f%% %s", i+1, r.prob*100, names[r.label])
		badge := image.Rect(r.rc.Min.X, r.rc.Min.Y,
			r.rc.Min.X+textWidth(text, scale)+scale+2*t, r.rc.Min.Y+10*scale+t)
		fillRect(canvas, badge, col)
		drawString(canvas, r.rc.Min.X+t+scale/2, r.rc.Min.Y+t+scale/2, scale, text,
			color.RGBA{R: 255, G: 255, B: 255, A: 255})
	}

	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return jpeg.Encode(f, canvas, &jpeg.Options{Quality: 92})
}

func boxedPath(path string) string {
	return strings.TrimSuffix(path, filepath.Ext(path)) + "_box.jpg"
}

func main() {
	modelPath := flag.String("model", "kani_model.tflite", "path to model file")
	whole := flag.Bool("whole", false, "classify the whole image, no region detection")
	box := flag.Bool("box", false, "also write <image>_box.jpg with detected regions framed (green = 松葉ガニ, blue = ベニズワイガニ)")
	verbose := flag.Bool("v", false, "also list dropped regions (その他 and below-threshold) with their probabilities")
	minProb := flag.Float64("minprob", 0.45, "minimum probability a species needs for a region to count as a crab")
	flag.Parse()
	if flag.NArg() == 0 {
		fmt.Fprintln(os.Stderr, "usage: go-kani-tflite [-model kani_model.tflite] [-whole] [-box] image.jpg ...")
		os.Exit(2)
	}

	model := tflite.NewModelFromFile(*modelPath)
	if model == nil {
		log.Fatal("cannot load model")
	}
	defer model.Delete()

	interpreter := tflite.NewInterpreter(model, nil)
	if interpreter == nil {
		log.Fatal("cannot create interpreter")
	}
	defer interpreter.Delete()

	if interpreter.AllocateTensors() != tflite.OK {
		log.Fatal("cannot allocate tensors")
	}

	for _, path := range flag.Args() {
		img, err := loadImage(path)
		if err != nil {
			log.Fatal(err)
		}
		sub, ok := img.(interface {
			SubImage(r image.Rectangle) image.Image
		})
		rects := feature.Segments(img)
		var results []result
		if *whole || !ok || len(rects) == 0 {
			r, confident := judge(interpreter, img, img.Bounds(), *minProb)
			switch {
			case confident:
				fmt.Printf("%s: %s (%.1f%%)\n", path, names[r.label], r.prob*100)
				results = append(results, r)
			case r.label == other:
				fmt.Printf("%s: カニは見つかりませんでした\n", path)
			default:
				fmt.Printf("%s: はっきりしません — %s? (%.1f%%)\n", path, names[r.label], r.prob*100)
			}
		} else {
			var uncertain []result
			skipped := 0
			for _, rc := range rects {
				r, confident := judge(interpreter, sub.SubImage(rc), rc, *minProb)
				if *verbose && !confident {
					fmt.Printf("  dropped (%d,%d)-(%d,%d): %s (%.1f%%)\n",
						rc.Min.X, rc.Min.Y, rc.Max.X, rc.Max.Y, names[r.label], r.prob*100)
				}
				switch {
				case confident:
					results = append(results, r)
				case r.label == other:
					skipped++
				default:
					uncertain = append(uncertain, r)
				}
			}
			if len(results) == 0 && len(uncertain) > 0 {
				// no region reached a majority: report the best guess
				// honestly as a guess instead of pretending there is no crab
				best := uncertain[0]
				for _, r := range uncertain[1:] {
					if r.prob > best.prob {
						best = r
					}
				}
				fmt.Printf("%s: はっきりしません — %s? (%.1f%%)\n", path, names[best.label], best.prob*100)
			} else if len(results) == 0 {
				fmt.Printf("%s: カニは見つかりませんでした (その他 %d 領域)\n", path, skipped)
			} else {
				fmt.Printf("%s: %d regions", path, len(results))
				if n := skipped + len(uncertain); n > 0 {
					fmt.Printf(" (その他・不確か %d 領域を除外)", n)
				}
				fmt.Println()
				for i, r := range results {
					fmt.Printf("  [%d] (%d,%d)-(%d,%d): %s (%.1f%%)\n",
						i+1, r.rc.Min.X, r.rc.Min.Y, r.rc.Max.X, r.rc.Max.Y,
						names[r.label], r.prob*100)
				}
			}
		}
		if *box {
			out := boxedPath(path)
			if err := writeBoxed(img, results, out); err != nil {
				log.Fatal(err)
			}
			fmt.Println("wrote " + out)
		}
	}
}
