// Command go-kani-tflite classifies crab photos as 松葉ガニ (matsuba) or
// ベニズワイガニ (benizuwai) with the trained TensorFlow Lite model.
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
	"github.com/mattn/go-kani-tflite/synth"
)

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

func main() {
	modelPath := flag.String("model", "kani_model.tflite", "path to model file")
	flag.Parse()
	if flag.NArg() == 0 {
		fmt.Fprintln(os.Stderr, "usage: go-kani-tflite [-model kani_model.tflite] image.jpg ...")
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
		best := argmax(p)
		fmt.Printf("%s: %s (%.1f%%)\n", path, synth.Names[best], p[best]*100)
	}
}
