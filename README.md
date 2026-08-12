# go-kani-tflite

Classify 松葉ガニ (matsuba, male snow crab) vs ベニズワイガニ (benizuwai,
red snow crab) with a neural network, in Go only.

A sibling project of
[go-fizzbuzz-tflite](https://github.com/mattn/go-fizzbuzz-tflite): the model
is trained in pure Go with a hand-written backprop/Adam implementation — no
Python and no TensorFlow — and the `.tflite` flatbuffer is generated directly
from Go, then run with [go-tflite](https://github.com/mattn/go-tflite).

## How it can possibly work

There is no public photo dataset of the two species, so this does not train a
CNN on photos. Instead it relies on the fact that the two species separate
well by color when raw:

* 松葉ガニ: dull brownish-orange carapace, white belly
* ベニズワイガニ: vivid red all over, even before boiling

The pipeline is:

1. `synth` renders synthetic top-view crab images (background + legs +
   elliptic carapace) by sampling each species' color distribution.
2. `feature` reduces any image to 6 numbers: mean R/G/B, mean saturation and
   the mean hue direction (cos, sin) of the saturated, non-dark pixels —
   which drops typical backgrounds such as ice, trays or concrete.
3. `cmd/train` trains a tiny MLP (6 → Dense(16) → tanh → Dense(2) → softmax,
   146 params) on those features and writes `kani_model.tflite`.
4. `main.go` loads a JPEG/PNG, extracts the same features, and classifies it
   with the TensorFlow Lite interpreter.

Training and inference share the same `feature.Extract`, so the model always
sees features produced by the exact same code path.

## Usage

Train (pure Go, no C dependencies, ~3s of which almost all is rendering the
4000 synthetic training images — training itself is ~150ms):

```
$ go run ./cmd/train
data: 4000 train / 1000 test synthetic crabs rendered in 3.209s
model: dense(6->16) tanh, dense(16->2) softmax, 146 params
epoch  10/100 - loss: 0.0702 - accuracy: 0.9960
...
epoch 100/100 - loss: 0.0021 - accuracy: 1.0000
training took 151.321839ms
test  - loss: 0.0017 - accuracy: 1.0000
wrote kani_model.tflite
```

Generate sample images to try it on:

```
$ go run ./cmd/gensample
wrote testdata/matsuba_1.png
...
wrote testdata/benizuwai_3.png
```

Classify (requires the TensorFlow Lite C library, see
[go-tflite](https://github.com/mattn/go-tflite#requirements)):

```
$ go run . testdata/matsuba_1.png testdata/benizuwai_1.png
testdata/matsuba_1.png: 松葉ガニ (100.0%)
testdata/benizuwai_1.png: ベニズワイガニ (99.9%)
```

Your own photos work too — `go run . photo.jpg`.

## Limitations

This is a color model, honestly labeled as such:

* It assumes **raw** crabs. Boiled matsuba turns red as well, and the two
  species get much harder to tell apart by color alone.
* Training data is synthetic. The 100% test accuracy above is accuracy on
  the synthetic distribution, not on real market photos; a photo with heavy
  color cast, mixed subjects, or a dominant saturated background can fool it.
* Everything that actually distinguishes the species beyond color — shell
  thickness, belly color, leg proportions — is invisible to a 6-dimensional
  color feature.

Telling the crabs apart from real photos properly would need a CNN and a
real labeled dataset, which is GPU-and-Python territory, not a 146-parameter
pure-Go MLP.

## License

MIT

## Author

Yasuhiro Matsumoto (a.k.a. mattn)
