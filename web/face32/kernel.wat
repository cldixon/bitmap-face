;; The decoder's inner loops, for engines with WebAssembly SIMD.
;;
;; decoder.js holds the same four routines in plain JavaScript and falls back
;; to them when this module cannot be instantiated. The two are written to do
;; the same float32 operations in the same order, so they agree to the last
;; bit; web/face32/face32.test.ts checks that they do.
;;
;; All pointers are byte offsets into the shared memory; every array is
;; little-endian float32. Activations are y, x, channel.
;;
;; Rebuild kernel.wasm.js after editing:   bun web/face32/build-kernel.ts
(module
  (import "env" "memory" (memory 1))

  ;; out[0..m) += sum over i < n of x[i] * w[i*m .. i*m + m)        (m % 16 == 0)
  ;;
  ;; Sixteen outputs are held in four registers while the inputs go by, so the
  ;; inner loop is one splat and four multiply-adds with no stores.
  (func $affine (export "affine")
    (param $x i32) (param $n i32) (param $w i32) (param $out i32) (param $m i32)
    (local $o i32) (local $i i32) (local $wp i32) (local $xp i32) (local $op i32)
    (local $stride i32)
    (local $a0 v128) (local $a1 v128) (local $a2 v128) (local $a3 v128) (local $xv v128)
    (local.set $stride (i32.shl (local.get $m) (i32.const 2)))
    (block $done
      (loop $chunk
        (br_if $done (i32.ge_u (local.get $o) (local.get $m)))
        (local.set $op (i32.add (local.get $out) (i32.shl (local.get $o) (i32.const 2))))
        (local.set $a0 (v128.load (local.get $op)))
        (local.set $a1 (v128.load offset=16 (local.get $op)))
        (local.set $a2 (v128.load offset=32 (local.get $op)))
        (local.set $a3 (v128.load offset=48 (local.get $op)))
        (local.set $wp (i32.add (local.get $w) (i32.shl (local.get $o) (i32.const 2))))
        (local.set $xp (local.get $x))
        (local.set $i (local.get $n))
        (block $fed
          (loop $feed
            (br_if $fed (i32.eqz (local.get $i)))
            (local.set $xv (v128.load32_splat (local.get $xp)))
            (local.set $a0 (f32x4.add (local.get $a0)
              (f32x4.mul (local.get $xv) (v128.load (local.get $wp)))))
            (local.set $a1 (f32x4.add (local.get $a1)
              (f32x4.mul (local.get $xv) (v128.load offset=16 (local.get $wp)))))
            (local.set $a2 (f32x4.add (local.get $a2)
              (f32x4.mul (local.get $xv) (v128.load offset=32 (local.get $wp)))))
            (local.set $a3 (f32x4.add (local.get $a3)
              (f32x4.mul (local.get $xv) (v128.load offset=48 (local.get $wp)))))
            (local.set $wp (i32.add (local.get $wp) (local.get $stride)))
            (local.set $xp (i32.add (local.get $xp) (i32.const 4)))
            (local.set $i (i32.sub (local.get $i) (i32.const 1)))
            (br $feed)))
        (v128.store (local.get $op) (local.get $a0))
        (v128.store offset=16 (local.get $op) (local.get $a1))
        (v128.store offset=32 (local.get $op) (local.get $a2))
        (v128.store offset=48 (local.get $op) (local.get $a3))
        (local.set $o (i32.add (local.get $o) (i32.const 16)))
        (br $chunk))))

  ;; Transposed convolution, kernel 4, stride 2, padding 1: h x h x ic -> 2h x 2h x oc.
  ;; w is [ky][kx][ic][oc]. Output row oy takes input row iy through kernel row ky
  ;; where oy = 2*iy - 1 + ky, so each output pixel has at most two rows and two
  ;; columns feeding it. Taps are visited ky ascending, then kx ascending.
  (func (export "up")
    (param $in i32) (param $h i32) (param $ic i32) (param $w i32) (param $b i32)
    (param $out i32) (param $oc i32)
    (local $oy i32) (local $ox i32) (local $ky i32) (local $kx i32)
    (local $iy i32) (local $ix i32) (local $t i32) (local $h2 i32)
    (local $op i32) (local $j i32) (local $tap i32) (local $row i32) (local $px i32)
    (local.set $h2 (i32.shl (local.get $h) (i32.const 1)))
    (local.set $row (i32.shl (local.get $oc) (i32.const 2)))
    (local.set $px (i32.shl (local.get $ic) (i32.const 2)))
    (local.set $tap (i32.mul (local.get $px) (local.get $oc)))
    (local.set $op (local.get $out))
    (loop $rows
      (local.set $ox (i32.const 0))
      (loop $cols
        ;; start from the bias
        (local.set $j (i32.const 0))
        (loop $bias
          (v128.store (i32.add (local.get $op) (local.get $j))
            (v128.load (i32.add (local.get $b) (local.get $j))))
          (local.set $j (i32.add (local.get $j) (i32.const 16)))
          (br_if $bias (i32.lt_u (local.get $j) (local.get $row))))
        (local.set $ky (i32.const 0))
        (loop $kys
          (block $nexty
            (local.set $t (i32.sub (i32.add (local.get $oy) (i32.const 1)) (local.get $ky)))
            (br_if $nexty (i32.and (local.get $t) (i32.const 1)))
            (local.set $iy (i32.shr_s (local.get $t) (i32.const 1)))
            (br_if $nexty (i32.ge_u (local.get $iy) (local.get $h)))
            (local.set $kx (i32.const 0))
            (loop $kxs
              (block $nextx
                (local.set $t (i32.sub (i32.add (local.get $ox) (i32.const 1)) (local.get $kx)))
                (br_if $nextx (i32.and (local.get $t) (i32.const 1)))
                (local.set $ix (i32.shr_s (local.get $t) (i32.const 1)))
                (br_if $nextx (i32.ge_u (local.get $ix) (local.get $h)))
                (call $affine
                  (i32.add (local.get $in)
                    (i32.mul (local.get $px)
                      (i32.add (i32.mul (local.get $iy) (local.get $h)) (local.get $ix))))
                  (local.get $ic)
                  (i32.add (local.get $w)
                    (i32.mul (local.get $tap)
                      (i32.add (i32.shl (local.get $ky) (i32.const 2)) (local.get $kx))))
                  (local.get $op)
                  (local.get $oc)))
              (local.set $kx (i32.add (local.get $kx) (i32.const 1)))
              (br_if $kxs (i32.lt_u (local.get $kx) (i32.const 4)))))
          (local.set $ky (i32.add (local.get $ky) (i32.const 1)))
          (br_if $kys (i32.lt_u (local.get $ky) (i32.const 4))))
        (local.set $op (i32.add (local.get $op) (local.get $row)))
        (local.set $ox (i32.add (local.get $ox) (i32.const 1)))
        (br_if $cols (i32.lt_u (local.get $ox) (local.get $h2))))
      (local.set $oy (i32.add (local.get $oy) (i32.const 1)))
      (br_if $rows (i32.lt_u (local.get $oy) (local.get $h2)))))

  ;; 3 x 3 convolution, padding 1, one output channel: h x h x ic -> h x h.   (ic % 4 == 0)
  ;; w is [ky][kx][ic]. Four running sums, one per lane (channel index mod 4),
  ;; across every tap that lands inside the picture; then
  ;; out = bias + ((s0 + s1) + (s2 + s3)).
  (func (export "conv3")
    (param $in i32) (param $h i32) (param $ic i32) (param $w i32) (param $bias f32)
    (param $out i32)
    (local $y i32) (local $x i32) (local $ky i32) (local $kx i32)
    (local $sy i32) (local $sx i32) (local $px i32) (local $ip i32) (local $wp i32)
    (local $j i32) (local $acc v128)
    (local.set $px (i32.shl (local.get $ic) (i32.const 2)))
    (loop $rows
      (local.set $x (i32.const 0))
      (loop $cols
        (local.set $acc (v128.const f32x4 0 0 0 0))
        (local.set $ky (i32.const 0))
        (loop $kys
          (block $nexty
            (local.set $sy (i32.sub (i32.add (local.get $y) (local.get $ky)) (i32.const 1)))
            (br_if $nexty (i32.ge_u (local.get $sy) (local.get $h)))
            (local.set $kx (i32.const 0))
            (loop $kxs
              (block $nextx
                (local.set $sx (i32.sub (i32.add (local.get $x) (local.get $kx)) (i32.const 1)))
                (br_if $nextx (i32.ge_u (local.get $sx) (local.get $h)))
                (local.set $ip (i32.add (local.get $in)
                  (i32.mul (local.get $px)
                    (i32.add (i32.mul (local.get $sy) (local.get $h)) (local.get $sx)))))
                (local.set $wp (i32.add (local.get $w)
                  (i32.mul (local.get $px)
                    (i32.add (i32.mul (local.get $ky) (i32.const 3)) (local.get $kx)))))
                (local.set $j (i32.const 0))
                (loop $chans
                  (local.set $acc (f32x4.add (local.get $acc)
                    (f32x4.mul
                      (v128.load (i32.add (local.get $ip) (local.get $j)))
                      (v128.load (i32.add (local.get $wp) (local.get $j))))))
                  (local.set $j (i32.add (local.get $j) (i32.const 16)))
                  (br_if $chans (i32.lt_u (local.get $j) (local.get $px)))))
              (local.set $kx (i32.add (local.get $kx) (i32.const 1)))
              (br_if $kxs (i32.lt_u (local.get $kx) (i32.const 3)))))
          (local.set $ky (i32.add (local.get $ky) (i32.const 1)))
          (br_if $kys (i32.lt_u (local.get $ky) (i32.const 3))))
        (f32.store (local.get $out)
          (f32.add (local.get $bias)
            (f32.add
              (f32.add (f32x4.extract_lane 0 (local.get $acc))
                       (f32x4.extract_lane 1 (local.get $acc)))
              (f32.add (f32x4.extract_lane 2 (local.get $acc))
                       (f32x4.extract_lane 3 (local.get $acc))))))
        (local.set $out (i32.add (local.get $out) (i32.const 4)))
        (local.set $x (i32.add (local.get $x) (i32.const 1)))
        (br_if $cols (i32.lt_u (local.get $x) (local.get $h))))
      (local.set $y (i32.add (local.get $y) (i32.const 1)))
      (br_if $rows (i32.lt_u (local.get $y) (local.get $h)))))

  ;; GELU in place over n values, from a table of gelu(-8 + i/1024), i = 0..16384,
  ;; with linear interpolation. Below -8 the true value is under 1e-14, so 0;
  ;; above 8 it is x to float32 precision.
  (func (export "gelu") (param $p i32) (param $n i32) (param $lut i32)
    (local $x f32) (local $t f32) (local $i i32) (local $lp i32) (local $a f32)
    (block $done
      (loop $next
        (br_if $done (i32.eqz (local.get $n)))
        (local.set $x (f32.load (local.get $p)))
        (if (i32.eqz (f32.ge (local.get $x) (f32.const 8)))
          (then
            (if (f32.le (local.get $x) (f32.const -8))
              (then (f32.store (local.get $p) (f32.const 0)))
              (else
                (local.set $t (f32.mul (f32.add (local.get $x) (f32.const 8)) (f32.const 1024)))
                (local.set $i (i32.trunc_sat_f32_s (local.get $t)))
                (local.set $lp (i32.add (local.get $lut) (i32.shl (local.get $i) (i32.const 2))))
                (local.set $a (f32.load (local.get $lp)))
                (f32.store (local.get $p)
                  (f32.add (local.get $a)
                    (f32.mul
                      (f32.sub (local.get $t) (f32.convert_i32_s (local.get $i)))
                      (f32.sub (f32.load offset=4 (local.get $lp)) (local.get $a)))))))))
        (local.set $p (i32.add (local.get $p) (i32.const 4)))
        (local.set $n (i32.sub (local.get $n) (i32.const 1)))
        (br $next)))))
