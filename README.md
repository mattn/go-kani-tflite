# go-kani-tflite

Classify 松葉ガニ (matsuba, male snow crab) vs ベニズワイガニ (benizuwai,
red snow crab) from photos with a neural network, in Go only.

A sibling project of
[go-fizzbuzz-tflite](https://github.com/mattn/go-fizzbuzz-tflite): the model
is trained in pure Go with a hand-written backprop/Adam implementation — no
Python and no TensorFlow — and the `.tflite` flatbuffer is generated directly
from Go, then run with [go-tflite](https://github.com/mattn/go-tflite).

## How it works

The two species separate reasonably well by color when raw: matsuba is dull
brownish orange, benizuwai is vivid red even before boiling. So instead of a
CNN over pixels, the pipeline runs a tiny MLP over color statistics:

1. `feature` reduces an image region to 14 numbers: a saturation-weighted
   hue histogram (12 bins of 15° across the warm half of the hue circle)
   plus mean saturation and mean value. Only warm-hued, saturated,
   not-too-dark pixels count as crab; ice, trays, blue coolers and green
   tarps are excluded by construction. Pixels are center-weighted, since
   crabs sit near the middle of a frame more often than backgrounds do.
2. `cmd/train` trains dense(14→16) tanh, dense(16→2) softmax — 274
   parameters — on **real photos** from Wikimedia Commons
   ([`data/`](data/ATTRIBUTION.md), 7 matsuba + 4 benizuwai), expanding
   each photo into hundreds of random crops with hue/saturation/value
   jitter, and writes `kani_model.tflite`.
3. `main.go` finds connected regions of crab-like pixels in a photo and
   classifies each region with the TensorFlow Lite interpreter, so several
   crabs in one photo get separate answers — as long as they are placed
   apart; touching crabs merge into one region.

Training and inference share the same extraction code, so the model always
sees features produced by the exact same code path.

## Usage

Train (pure Go, no C dependencies). With only 11 photos, accuracy is
measured by leave-one-photo-out cross-validation: for every photo a model
is trained from scratch on the others and must classify the photo it has
never seen.

```
$ go run ./cmd/train
data: 11 photos (松葉ガニ 7, ベニズワイガニ 4), 320 crops per class
model: dense(14->16) tanh, dense(16->2) softmax, 274 params
cv  1/11 ok data/matsuba/bonnebay.jpg -> 松葉ガニ (100.0%)
cv  2/11 NG data/matsuba/bucket.jpg   -> ベニズワイガニ (98.5%)
...
cv 11/11 ok data/benizuwai/teradomari.jpg -> ベニズワイガニ (99.6%)
leave-one-photo-out: 9/11 correct (1m28s)
final training on 635 crops took 78ms
wrote kani_model.tflite
```

Classify photos (requires the TensorFlow Lite C library, see
[go-tflite](https://github.com/mattn/go-tflite#requirements)):

```
$ go run . data/benizuwai/teradomari.jpg
data/benizuwai/teradomari.jpg: ベニズワイガニ (99.7%)
```

A photo with several separated crabs is reported per region
(`-whole` disables this):

```
$ go run . mixed.jpg
mixed.jpg: 2 regions
  [1] (540,70)-(1500,721): ベニズワイガニ (86.1%)
  [2] (0,0)-(480,358): 松葉ガニ (83.1%)
```

`-box` additionally writes `<image>_box.jpg` with every region framed in
its species color — green for 松葉ガニ, blue for ベニズワイガニ — and
tagged with its region number:

```
$ go run . -box mixed.jpg
...
wrote mixed_box.jpg
```

## Limitations

This is a color model working from 11 photos, honestly labeled as such:

* It assumes **raw** crabs. Boiled matsuba turns red as well and will read
  as benizuwai.
* Leave-one-photo-out accuracy is 9/11. The two known failures are
  instructive: a matsuba photo whose warm wooden floor and saturated
  lighting push its statistics into benizuwai territory, and a benizuwai
  photo shot in dark styled lighting that reads as brown. Strong color
  casts beat a color model.
* Anything warm-colored counts as "crab pixels" — wooden floors, and
  human skin included. A hand holding the crab is part of the measurement.
* Region detection is connectivity-based: crabs piled on ice merge into
  one region and get one combined answer.

Doing this properly would need a CNN and a real labeled dataset — GPU and
Python territory. The point here is how far a 274-parameter pure-Go model
gets on real photos.

## License

MIT (code). Training photos are CC-licensed, see
[data/ATTRIBUTION.md](data/ATTRIBUTION.md).

## Author

Yasuhiro Matsumoto (a.k.a. mattn)
