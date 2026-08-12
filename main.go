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
	_ "image/jpeg"
	_ "image/png"
	"log"
	"os"

	"github.com/mattn/go-tflite"

	"github.com/mattn/go-kani-tflite/feature"
)

var names = [2]string{"松葉ガニ", "ベニズワイガニ"}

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

func main() {
	modelPath := flag.String("model", "kani_model.tflite", "path to model file")
	whole := flag.Bool("whole", false, "classify the whole image, no region detection")
	flag.Parse()
	if flag.NArg() == 0 {
		fmt.Fprintln(os.Stderr, "usage: go-kani-tflite [-model kani_model.tflite] [-whole] image.jpg ...")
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
		if *whole || !ok || len(rects) <= 1 {
			label, prob := classify(interpreter, img)
			fmt.Printf("%s: %s (%.1f%%)\n", path, names[label], prob*100)
			continue
		}
		fmt.Printf("%s: %d regions\n", path, len(rects))
		for i, rc := range rects {
			label, prob := classify(interpreter, sub.SubImage(rc))
			fmt.Printf("  [%d] (%d,%d)-(%d,%d): %s (%.1f%%)\n",
				i+1, rc.Min.X, rc.Min.Y, rc.Max.X, rc.Max.Y, names[label], prob*100)
		}
	}
}
