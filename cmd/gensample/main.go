// Command gensample writes synthetic crab images as PNG files, for trying
// out the classifier without real photos.
package main

import (
	"flag"
	"fmt"
	"image/png"
	"log"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/mattn/go-kani-tflite/synth"
)

func main() {
	dir := flag.String("o", "testdata", "output directory")
	n := flag.Int("n", 3, "images per species")
	seed := flag.Int64("seed", 42, "random seed")
	flag.Parse()

	r := rand.New(rand.NewSource(*seed))
	if err := os.MkdirAll(*dir, 0755); err != nil {
		log.Fatal(err)
	}
	files := [synth.Classes]string{"matsuba", "benizuwai"}
	for species, name := range files {
		for i := 1; i <= *n; i++ {
			path := filepath.Join(*dir, fmt.Sprintf("%s_%d.png", name, i))
			f, err := os.Create(path)
			if err != nil {
				log.Fatal(err)
			}
			if err := png.Encode(f, synth.Generate(r, species)); err != nil {
				log.Fatal(err)
			}
			f.Close()
			fmt.Println("wrote " + path)
		}
	}
}
