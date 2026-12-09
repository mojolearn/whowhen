# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""The classifier: mojolearn's GradientBoosting through the Mojolearn core's C library
(capi/mojolearn_core.h), with whowhen/scorers.py's settings and its fit_score.

The library is opened once by path. GradientBoosting answers MOJOLEARN_GIL_FREE, so states on
different threads may fit at once; each fit here makes, fits, scores and frees its own state.
"""
from std.ffi import OwnedDLHandle

comptime _VALUE_INT = 0
comptime _VALUE_FLOAT = 1
comptime _VALUE_TEXT = 3
comptime _DTYPE_F32 = 0
comptime _DTYPE_F64 = 1
comptime _OP_PREDICT_PROBA = 5
comptime GIL_FREE = 268435456

comptime N_ESTIMATORS = 300
comptime LEARNING_RATE = 0.05
comptime MAX_DEPTH = 6


def _cstr(s: String) -> List[UInt8]:
    var b = List[UInt8](capacity=s.byte_length() + 1)
    for c in s.as_bytes():
        b.append(c)
    b.append(0)
    return b^


struct Scorer(Movable):
    var lib: OwnedDLHandle
    var path: String
    var version: String

    def __init__(out self, path: String) raises:
        self.lib = OwnedDLHandle(path, flags=2)
        self.path = path
        for name in ["mojolearn_estimator_new_named", "mojolearn_member_fit", "mojolearn_member_call",
                     "mojolearn_member_free", "mojolearn_core_last_error", "mojolearn_core_version"]:
            if not self.lib.check_symbol(name):
                raise Error("whowhen: " + path + " is not a Mojolearn core library (no " + name + ")")
        var n = List[Int](length=1, fill=0)
        _ = self.lib.get_function[Int]("mojolearn_core_version")(0, 0, Int(n.unsafe_ptr()))
        var buf = List[UInt8](length=n[0] + 1, fill=0)
        _ = self.lib.get_function[Int]("mojolearn_core_version")(Int(buf.unsafe_ptr()), n[0] + 1, Int(n.unsafe_ptr()))
        var v = String("")
        for i in range(n[0]):
            v += chr(Int(buf[i]))
        self.version = v^
        _ = buf^
        _ = n^

    def error(self) -> String:
        var cap = 8192
        var buf = List[UInt8](length=cap, fill=0)
        try:
            _ = self.lib.get_function[Int]("mojolearn_core_last_error")(Int(buf.unsafe_ptr()), cap)
        except:
            return String("mojolearn: (no refusal text)")
        var s = String("")
        for i in range(cap):
            if buf[i] == 0:
                break
            s += chr(Int(buf[i]))
        _ = buf^
        return s^

    def fit_score(self, seed: Int, xtr: List[Float32], ytr: List[Int], rows_tr: Int, xte: List[Float32],
                  rows_te: Int, k: Int) raises -> List[Float64]:
        """scorers.fit_score: a fresh GradientBoosting fitted on (xtr, ytr), the positive-class score
        of each row of xte. xtr and xte are row-major with k columns."""
        var test = xte.copy()
        # A column with a missing value among the scored rows but none among the training rows:
        # fill those with a value below every observed one, as the boosting library would read it.
        for j in range(k):
            var test_nan = False
            for i in range(rows_te):
                var v = test[i * k + j]
                if v != v:
                    test_nan = True
                    break
            if not test_nan:
                continue
            var train_nan = False
            var low = Float32(0)
            for i in range(rows_tr):
                var v = xtr[i * k + j]
                if v != v:
                    train_nan = True
                    break
                if i == 0 or v < low:
                    low = v
            if train_nan or rows_tr == 0:
                continue
            low = (low - abs(low)) - 1
            for i in range(rows_te):
                var v = test[i * k + j]
                if v != v:
                    test[i * k + j] = low
        var y = List[Float32](capacity=rows_tr)
        for v in ytr:
            y.append(Float32(v))
        # GradientBoosting(loss="Logloss", n_estimators=300, learning_rate=0.05, max_depth=6,
        #                  grow_policy="SymmetricTree", boosting_type="Plain", random_state=seed)
        var k_loss = _cstr("loss")
        var k_n = _cstr("n_estimators")
        var k_lr = _cstr("learning_rate")
        var k_depth = _cstr("max_depth")
        var k_grow = _cstr("grow_policy")
        var k_boost = _cstr("boosting_type")
        var k_seed = _cstr("random_state")
        var v_loss = _cstr("Logloss")
        var v_grow = _cstr("SymmetricTree")
        var v_boost = _cstr("Plain")
        var name = _cstr("GradientBoosting")
        var keys: List[Int] = [Int(k_loss.unsafe_ptr()), Int(k_n.unsafe_ptr()), Int(k_lr.unsafe_ptr()),
                               Int(k_depth.unsafe_ptr()), Int(k_grow.unsafe_ptr()), Int(k_boost.unsafe_ptr()),
                               Int(k_seed.unsafe_ptr())]
        var kinds: List[Int64] = [_VALUE_TEXT, _VALUE_INT, _VALUE_FLOAT, _VALUE_INT, _VALUE_TEXT, _VALUE_TEXT,
                                  _VALUE_INT]
        var numbers: List[Float64] = [0.0, Float64(N_ESTIMATORS), LEARNING_RATE, Float64(MAX_DEPTH), 0.0, 0.0, 0.0]
        var integers: List[Int64] = [0, N_ESTIMATORS, 0, MAX_DEPTH, 0, 0, Int64(seed)]
        var texts: List[Int] = [Int(v_loss.unsafe_ptr()), 0, 0, 0, Int(v_grow.unsafe_ptr()), Int(v_boost.unsafe_ptr()), 0]
        var fam = List[Int64](length=1, fill=0)
        var st = List[Int64](length=1, fill=0)
        var r = self.lib.get_function[Int]("mojolearn_estimator_new_named")(
            Int(name.unsafe_ptr()), 7, Int(keys.unsafe_ptr()), Int(kinds.unsafe_ptr()), Int(numbers.unsafe_ptr()),
            Int(integers.unsafe_ptr()), Int(texts.unsafe_ptr()), 0, Int(fam.unsafe_ptr()), Int(st.unsafe_ptr()))
        _ = k_loss^
        _ = k_n^
        _ = k_lr^
        _ = k_depth^
        _ = k_grow^
        _ = k_boost^
        _ = k_seed^
        _ = v_loss^
        _ = v_grow^
        _ = v_boost^
        _ = name^
        _ = keys^
        _ = kinds^
        _ = numbers^
        _ = integers^
        _ = texts^
        if r != 0:
            raise Error(self.error())
        var family = Int(fam[0])
        var state = Int(st[0])
        r = self.lib.get_function[Int]("mojolearn_member_fit")(
            family, state, Int(xtr.unsafe_ptr()), rows_tr, k, _DTYPE_F32,
            Int(y.unsafe_ptr()), rows_tr, 1, _DTYPE_F32, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        _ = y^
        if r != 0:
            var e = self.error()
            _ = self.lib.get_function[Int]("mojolearn_member_free")(family, state)
            raise Error(e)
        var proba = List[Float64](length=rows_te * 2, fill=0)
        r = self.lib.get_function[Int]("mojolearn_member_call")(
            family, state, _OP_PREDICT_PROBA, Int(test.unsafe_ptr()), rows_te, k, _DTYPE_F32,
            0, 0, 0, 0, 0, 0, 0, Int(proba.unsafe_ptr()), rows_te, 2, _DTYPE_F64, 0, 0)
        _ = test^
        var e2 = self.error() if r != 0 else String("")
        _ = self.lib.get_function[Int]("mojolearn_member_free")(family, state)
        if r != 0:
            raise Error(e2)
        var out = List[Float64](capacity=rows_te)
        for i in range(rows_te):
            out.append(proba[i * 2 + 1])
        return out^
