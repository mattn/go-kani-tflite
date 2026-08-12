// Command train synthesizes crab images, trains the classifier on their
// color features with a hand-written backprop/Adam loop (no TensorFlow, no
// C), and writes the result as a TensorFlow Lite flatbuffer.
package main

import (
	"encoding/binary"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"time"

	flatbuffers "github.com/google/flatbuffers/go"

	"github.com/mattn/go-kani-tflite/feature"
	"github.com/mattn/go-kani-tflite/synth"
)

const (
	inputs  = feature.Dim
	hidden  = 16
	classes = synth.Classes

	trainPerClass = 2000
	testPerClass  = 500
	epochs        = 100
	batchSize     = 64

	// Adam (Keras defaults)
	lr      = 0.001
	beta1   = 0.9
	beta2   = 0.999
	epsilon = 1e-7
)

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

func evaluate(l1, l2 *dense, x, y [][]float64) (loss, acc float64) {
	var h [hidden]float64
	var p [classes]float64
	for n := range x {
		forward(l1, l2, x[n], &h, &p)
		loss -= math.Log(math.Max(p[argmax(y[n])], 1e-12))
		if argmax(p[:]) == argmax(y[n]) {
			acc++
		}
	}
	return loss / float64(len(x)), acc / float64(len(x))
}

// dataset renders n synthetic crabs per species and extracts their features.
func dataset(r *rand.Rand, perClass int) (x, y [][]float64) {
	for species := 0; species < classes; species++ {
		onehot := make([]float64, classes)
		onehot[species] = 1
		for i := 0; i < perClass; i++ {
			f := feature.Extract(synth.Generate(r, species))
			x = append(x, f[:])
			y = append(y, onehot)
		}
	}
	return x, y
}

func main() {
	output := flag.String("o", "kani_model.tflite", "output model file")
	seed := flag.Int64("seed", 1, "random seed")
	flag.Parse()

	r := rand.New(rand.NewSource(*seed))

	started := time.Now()
	trX, trY := dataset(r, trainPerClass)
	teX, teY := dataset(r, testPerClass)
	fmt.Printf("data: %d train / %d test synthetic crabs rendered in %v\n",
		len(trX), len(teX), time.Since(started).Round(time.Millisecond))

	l1 := newDense(inputs, hidden, r)
	l2 := newDense(hidden, classes, r)
	fmt.Printf("model: dense(%d->%d) tanh, dense(%d->%d) softmax, %d params\n",
		inputs, hidden, hidden, classes,
		len(l1.w)+len(l1.b)+len(l2.w)+len(l2.b))

	idx := make([]int, len(trX))
	for i := range idx {
		idx[i] = i
	}
	g := newGrad()

	started = time.Now()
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
		if epoch%10 == 0 || epoch == epochs {
			loss, acc := evaluate(l1, l2, trX, trY)
			fmt.Printf("epoch %3d/%d - loss: %.4f - accuracy: %.4f\n", epoch, epochs, loss, acc)
		}
	}
	fmt.Printf("training took %v\n", time.Since(started))

	loss, acc := evaluate(l1, l2, teX, teY)
	fmt.Printf("test  - loss: %.4f - accuracy: %.4f\n", loss, acc)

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
