// Command train trains the crab classifier on real photos (data/matsuba,
// data/benizuwai) with a hand-written backprop/Adam loop — no TensorFlow,
// no C — and writes the result as a TensorFlow Lite flatbuffer.
//
// Each photo is expanded into many random crops with color jitter, and the
// feature vector of every crop is computed by the same feature.Extract code
// that inference uses. Because the dataset is only a dozen photos, accuracy
// is reported with leave-one-photo-out cross-validation: for every photo, a
// model is trained from scratch on all the others and must classify the
// held-out photo it has never seen.
package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"time"

	flatbuffers "github.com/google/flatbuffers/go"

	"github.com/mattn/go-kani-tflite/feature"
)

const (
	inputs  = feature.Dim
	hidden  = 16
	classes = 3

	cropsPerClass = 320 // random crops per class, split across its photos
	epochs        = 300
	batchSize     = 64

	// Adam (Keras defaults)
	lr      = 0.001
	beta1   = 0.9
	beta2   = 0.999
	epsilon = 1e-7
)

// The third class exists so that warm-colored regions that are not crabs —
// faces, hands, cardboard, wood — have somewhere to go other than being
// forced into one of the two species.
var (
	labels = [classes]string{"松葉ガニ", "ベニズワイガニ", "その他"}
	dirs   = [classes]string{"data/matsuba", "data/benizuwai", "data/other"}
)

type photo struct {
	name  string
	label int
	img   image.Image
}

func loadPhotos() []photo {
	var photos []photo
	for label, dir := range dirs {
		paths, err := filepath.Glob(filepath.Join(dir, "*.jpg"))
		if err != nil || len(paths) == 0 {
			log.Fatalf("no photos in %s", dir)
		}
		sort.Strings(paths)
		for _, path := range paths {
			f, err := os.Open(path)
			if err != nil {
				log.Fatal(err)
			}
			img, _, err := image.Decode(f)
			f.Close()
			if err != nil {
				log.Fatalf("%s: %v", path, err)
			}
			photos = append(photos, photo{name: path, label: label, img: img})
		}
	}
	return photos
}

type subImager interface {
	SubImage(r image.Rectangle) image.Image
}

// crops expands one photo into n feature vectors: random crops (half to
// nine-tenths of each dimension) with random hue/saturation/value jitter.
// Crops that barely contain any crab-like pixels are re-drawn.
func crops(r *rand.Rand, p photo, n int) [][]float64 {
	sub, ok := p.img.(subImager)
	if !ok {
		log.Fatalf("%s: image type %T does not support SubImage", p.name, p.img)
	}
	b := p.img.Bounds()
	var out [][]float64
	for i := 0; i < n; i++ {
		var vec [feature.Dim]float64
		for attempt := 0; attempt < 8; attempt++ {
			w := int(float64(b.Dx()) * (0.5 + r.Float64()*0.4))
			h := int(float64(b.Dy()) * (0.5 + r.Float64()*0.4))
			x := b.Min.X + r.Intn(b.Dx()-w+1)
			y := b.Min.Y + r.Intn(b.Dy()-h+1)
			var coverage float64
			// hue is the signal, so it gets only a small jitter; saturation
			// and value are mostly lighting, so they get wide jitters the
			// model cannot build on
			vec, coverage = feature.ExtractAugmented(
				sub.SubImage(image.Rect(x, y, x+w, y+h)),
				(r.Float64()*2-1)*6, // hue shift ±6°
				0.6+r.Float64()*0.8, // saturation ×[0.6, 1.4]
				0.6+r.Float64()*0.8, // value ×[0.6, 1.4]
			)
			if coverage >= 0.05 {
				break
			}
		}
		out = append(out, vec[:])
	}
	return out
}

// dataset builds the crop features of every photo except the ones whose
// index is in skip (used by cross-validation).
func dataset(r *rand.Rand, photos []photo, skip int) (x, y [][]float64) {
	count := [classes]int{}
	for i, p := range photos {
		if i != skip {
			count[p.label]++
		}
	}
	for i, p := range photos {
		if i == skip {
			continue
		}
		onehot := make([]float64, classes)
		onehot[p.label] = 1
		for _, vec := range crops(r, p, cropsPerClass/count[p.label]) {
			x = append(x, vec)
			y = append(y, onehot)
		}
	}
	return x, y
}

// dense is a fully connected layer with Adam optimizer state.
// w is row-major [in][out].
type dense struct {
	in, out        int
	w, b           []float64
	mw, vw, mb, vb []float64
}

func newDense(in, out int, r *rand.Rand) *dense {
	d := &dense{
		in: in, out: out,
		w: make([]float64, in*out), b: make([]float64, out),
		mw: make([]float64, in*out), vw: make([]float64, in*out),
		mb: make([]float64, out), vb: make([]float64, out),
	}
	// glorot_uniform (Keras Dense default)
	limit := math.Sqrt(6.0 / float64(in+out))
	for i := range d.w {
		d.w[i] = (r.Float64()*2 - 1) * limit
	}
	return d
}

// apply performs one Adam update from accumulated gradients, using the
// Keras 3 formulation (bias corrections folded into the learning rate,
// epsilon added to the uncorrected sqrt(v)).
func (d *dense) apply(gw, gb []float64, t int) {
	alpha := lr * math.Sqrt(1-math.Pow(beta2, float64(t))) / (1 - math.Pow(beta1, float64(t)))
	adam := func(w, m, v, g []float64) {
		for i, gi := range g {
			m[i] = beta1*m[i] + (1-beta1)*gi
			v[i] = beta2*v[i] + (1-beta2)*gi*gi
			w[i] -= alpha * m[i] / (math.Sqrt(v[i]) + epsilon)
		}
	}
	adam(d.w, d.mw, d.vw, gw)
	adam(d.b, d.mb, d.vb, gb)
}

// grad holds per-batch gradient accumulators, allocated once.
type grad struct {
	w1, b1, w2, b2 []float64
}

func newGrad() *grad {
	return &grad{
		w1: make([]float64, inputs*hidden),
		b1: make([]float64, hidden),
		w2: make([]float64, hidden*classes),
		b2: make([]float64, classes),
	}
}

func (g *grad) reset() {
	clear(g.w1)
	clear(g.b1)
	clear(g.w2)
	clear(g.b2)
}

// forward computes h = tanh(x.W1 + b1) and p = softmax(h.W2 + b2).
func forward(l1, l2 *dense, x []float64, h *[hidden]float64, p *[classes]float64) {
	copy(h[:], l1.b)
	for i, v := range x {
		w := l1.w[i*hidden : (i+1)*hidden]
		for j := range h {
			h[j] += v * w[j]
		}
	}
	for j := range h {
		h[j] = math.Tanh(h[j])
	}

	copy(p[:], l2.b)
	for j := range h {
		w := l2.w[j*classes : (j+1)*classes]
		for k := range p {
			p[k] += h[j] * w[k]
		}
	}
	max := p[0]
	for _, v := range p[1:] {
		if v > max {
			max = v
		}
	}
	var sum float64
	for k := range p {
		p[k] = math.Exp(p[k] - max)
		sum += p[k]
	}
	for k := range p {
		p[k] /= sum
	}
}

// step runs forward + backward for one sample and accumulates gradients.
func step(l1, l2 *dense, x, y []float64, invN float64, g *grad) {
	var h [hidden]float64
	var p [classes]float64
	forward(l1, l2, x, &h, &p)

	// categorical crossentropy + softmax: dz2 = (p - y) / n
	var d2 [classes]float64
	for k := range d2 {
		d2[k] = (p[k] - y[k]) * invN
		g.b2[k] += d2[k]
	}

	// gw2 += h x d2, dz1 = (dz2 . W2^T) * (1 - h^2)
	var d1 [hidden]float64
	for j := range h {
		w := l2.w[j*classes : (j+1)*classes]
		gw := g.w2[j*classes : (j+1)*classes]
		var dh float64
		for k, d := range d2 {
			gw[k] += h[j] * d
			dh += w[k] * d
		}
		d1[j] = dh * (1 - h[j]*h[j])
		g.b1[j] += d1[j]
	}
	for i, v := range x {
		gw := g.w1[i*hidden : (i+1)*hidden]
		for j := range d1 {
			gw[j] += v * d1[j]
		}
	}
}

func argmax(v []float64) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

// train fits a fresh model on the given crop features.
func train(r *rand.Rand, trX, trY [][]float64) (l1, l2 *dense) {
	l1 = newDense(inputs, hidden, r)
	l2 = newDense(hidden, classes, r)
	idx := make([]int, len(trX))
	for i := range idx {
		idx[i] = i
	}
	g := newGrad()
	t := 0
	for epoch := 1; epoch <= epochs; epoch++ {
		r.Shuffle(len(idx), func(i, j int) { idx[i], idx[j] = idx[j], idx[i] })
		for lo := 0; lo < len(idx); lo += batchSize {
			hi := min(lo+batchSize, len(idx))
			invN := 1 / float64(hi-lo)
			g.reset()
			for _, i := range idx[lo:hi] {
				step(l1, l2, trX[i], trY[i], invN, g)
			}
			t++
			l2.apply(g.w2, g.b2, t)
			l1.apply(g.w1, g.b1, t)
		}
	}
	return l1, l2
}

// classify runs a whole photo through the model the same way inference does.
func classify(l1, l2 *dense, img image.Image) (label int, prob float64) {
	f := feature.Extract(img)
	var h [hidden]float64
	var p [classes]float64
	forward(l1, l2, f[:], &h, &p)
	label = argmax(p[:])
	return label, p[label]
}

func main() {
	output := flag.String("o", "kani_model.tflite", "output model file")
	seed := flag.Int64("seed", 1, "random seed")
	flag.Parse()

	photos := loadPhotos()
	count := [classes]int{}
	for _, p := range photos {
		count[p.label]++
	}
	fmt.Printf("data: %d photos (%s %d, %s %d), %d crops per class\n",
		len(photos), labels[0], count[0], labels[1], count[1], cropsPerClass)
	fmt.Printf("model: dense(%d->%d) tanh, dense(%d->%d) softmax, %d params\n",
		inputs, hidden, hidden, classes,
		inputs*hidden+hidden+hidden*classes+classes)

	// leave-one-photo-out cross-validation
	started := time.Now()
	correct := 0
	for k, p := range photos {
		r := rand.New(rand.NewSource(*seed + int64(k)))
		trX, trY := dataset(r, photos, k)
		l1, l2 := train(r, trX, trY)
		got, prob := classify(l1, l2, p.img)
		mark := "ok"
		if got == p.label {
			correct++
		} else {
			mark = "NG"
		}
		fmt.Printf("cv %2d/%d %s %-25s -> %s (%.1f%%)\n",
			k+1, len(photos), mark, p.name, labels[got], prob*100)
	}
	fmt.Printf("leave-one-photo-out: %d/%d correct (%v)\n",
		correct, len(photos), time.Since(started).Round(time.Millisecond))

	// final model on all photos
	r := rand.New(rand.NewSource(*seed))
	trX, trY := dataset(r, photos, -1)
	started = time.Now()
	l1, l2 := train(r, trX, trY)
	fmt.Printf("final training on %d crops took %v\n", len(trX), time.Since(started).Round(time.Millisecond))

	if err := os.WriteFile(*output, buildTFLite(l1, l2), 0644); err != nil {
		log.Fatal(err)
	}
	fmt.Println("wrote " + *output)
}

// TFLite flatbuffer schema constants (tensorflow/lite/schema/schema.fbs).
const (
	opFullyConnected = 9
	opSoftmax        = 25
	opTanh           = 28

	optionsFullyConnected = 8 // BuiltinOptions union member index
	optionsSoftmax        = 9
)

func floatBytes(v []float64) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(float32(x)))
	}
	return b
}

// transposed returns d.w as a TFLite fully-connected filter: [out][in] row-major.
func (d *dense) transposed() []float64 {
	t := make([]float64, len(d.w))
	for i := 0; i < d.in; i++ {
		for j := 0; j < d.out; j++ {
			t[j*d.in+i] = d.w[i*d.out+j]
		}
	}
	return t
}

func fbIntVector(b *flatbuffers.Builder, vals []int32) flatbuffers.UOffsetT {
	b.StartVector(4, len(vals), 4)
	for i := len(vals) - 1; i >= 0; i-- {
		b.PrependInt32(vals[i])
	}
	return b.EndVector(len(vals))
}

func fbOffsetVector(b *flatbuffers.Builder, offs []flatbuffers.UOffsetT) flatbuffers.UOffsetT {
	b.StartVector(4, len(offs), 4)
	for i := len(offs) - 1; i >= 0; i-- {
		b.PrependUOffsetT(offs[i])
	}
	return b.EndVector(len(offs))
}

// fbBuffer builds a Buffer table. TFLite wants tensor data 16-byte aligned.
func fbBuffer(b *flatbuffers.Builder, data []byte) flatbuffers.UOffsetT {
	var off flatbuffers.UOffsetT
	if len(data) > 0 {
		b.Prep(16, len(data))
		off = b.CreateByteVector(data)
	}
	b.StartObject(1)
	if len(data) > 0 {
		b.PrependUOffsetTSlot(0, off, 0)
	}
	return b.EndObject()
}

// fbTensor builds a float32 Tensor table.
func fbTensor(b *flatbuffers.Builder, name string, shape []int32, buffer int32) flatbuffers.UOffsetT {
	nameOff := b.CreateString(name)
	shapeOff := fbIntVector(b, shape)
	b.StartObject(4)
	b.PrependUOffsetTSlot(0, shapeOff, 0)
	// slot 1 (type) omitted: FLOAT32 = 0 is the default
	b.PrependUint32Slot(2, uint32(buffer), 0)
	b.PrependUOffsetTSlot(3, nameOff, 0)
	return b.EndObject()
}

func fbOperatorCode(b *flatbuffers.Builder, code int32) flatbuffers.UOffsetT {
	b.StartObject(4)
	b.PrependInt8Slot(0, int8(code), 0) // deprecated_builtin_code
	b.PrependInt32Slot(3, code, 0)      // builtin_code
	return b.EndObject()
}

func fbOperator(b *flatbuffers.Builder, opcodeIndex uint32, inputs, outputs []int32, optionsType byte, options flatbuffers.UOffsetT) flatbuffers.UOffsetT {
	inOff := fbIntVector(b, inputs)
	outOff := fbIntVector(b, outputs)
	b.StartObject(5)
	b.PrependUint32Slot(0, opcodeIndex, 0)
	b.PrependUOffsetTSlot(1, inOff, 0)
	b.PrependUOffsetTSlot(2, outOff, 0)
	if optionsType != 0 {
		b.PrependByteSlot(3, optionsType, 0)
		b.PrependUOffsetTSlot(4, options, 0)
	}
	return b.EndObject()
}

func buildTFLite(l1, l2 *dense) []byte {
	b := flatbuffers.NewBuilder(16 * 1024)

	buffers := []flatbuffers.UOffsetT{
		fbBuffer(b, nil), // buffer 0 is the empty sentinel
		fbBuffer(b, floatBytes(l1.transposed())),
		fbBuffer(b, floatBytes(l1.b)),
		fbBuffer(b, floatBytes(l2.transposed())),
		fbBuffer(b, floatBytes(l2.b)),
	}

	tensors := []flatbuffers.UOffsetT{
		fbTensor(b, "input", []int32{1, inputs}, 0),
		fbTensor(b, "dense/kernel", []int32{hidden, inputs}, 1),
		fbTensor(b, "dense/bias", []int32{hidden}, 2),
		fbTensor(b, "dense/BiasAdd", []int32{1, hidden}, 0),
		fbTensor(b, "tanh", []int32{1, hidden}, 0),
		fbTensor(b, "dense_1/kernel", []int32{classes, hidden}, 3),
		fbTensor(b, "dense_1/bias", []int32{classes}, 4),
		fbTensor(b, "dense_1/BiasAdd", []int32{1, classes}, 0),
		fbTensor(b, "output", []int32{1, classes}, 0),
	}

	opcodes := []flatbuffers.UOffsetT{
		fbOperatorCode(b, opFullyConnected),
		fbOperatorCode(b, opTanh),
		fbOperatorCode(b, opSoftmax),
	}

	// FullyConnectedOptions: all fields default
	b.StartObject(4)
	fcOpts1 := b.EndObject()
	b.StartObject(4)
	fcOpts2 := b.EndObject()
	// SoftmaxOptions: beta = 1.0
	b.StartObject(1)
	b.PrependFloat32Slot(0, 1.0, 0.0)
	smOpts := b.EndObject()

	operators := []flatbuffers.UOffsetT{
		fbOperator(b, 0, []int32{0, 1, 2}, []int32{3}, optionsFullyConnected, fcOpts1),
		fbOperator(b, 1, []int32{3}, []int32{4}, 0, 0),
		fbOperator(b, 0, []int32{4, 5, 6}, []int32{7}, optionsFullyConnected, fcOpts2),
		fbOperator(b, 2, []int32{7}, []int32{8}, optionsSoftmax, smOpts),
	}

	subgraphName := b.CreateString("main")
	tensorsOff := fbOffsetVector(b, tensors)
	inputsOff := fbIntVector(b, []int32{0})
	outputsOff := fbIntVector(b, []int32{8})
	operatorsOff := fbOffsetVector(b, operators)
	b.StartObject(5)
	b.PrependUOffsetTSlot(0, tensorsOff, 0)
	b.PrependUOffsetTSlot(1, inputsOff, 0)
	b.PrependUOffsetTSlot(2, outputsOff, 0)
	b.PrependUOffsetTSlot(3, operatorsOff, 0)
	b.PrependUOffsetTSlot(4, subgraphName, 0)
	subgraph := b.EndObject()

	description := b.CreateString("Matsuba vs benizuwai crab classifier, trained in pure Go.")
	opcodesOff := fbOffsetVector(b, opcodes)
	subgraphsOff := fbOffsetVector(b, []flatbuffers.UOffsetT{subgraph})
	buffersOff := fbOffsetVector(b, buffers)
	b.StartObject(5)
	b.PrependUint32Slot(0, 3, 0) // schema version
	b.PrependUOffsetTSlot(1, opcodesOff, 0)
	b.PrependUOffsetTSlot(2, subgraphsOff, 0)
	b.PrependUOffsetTSlot(3, description, 0)
	b.PrependUOffsetTSlot(4, buffersOff, 0)
	model := b.EndObject()

	b.FinishWithFileIdentifier(model, []byte("TFL3"))
	return b.FinishedBytes()
}
