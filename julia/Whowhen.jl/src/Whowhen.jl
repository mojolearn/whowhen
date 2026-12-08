"""
    Whowhen

Julia front end for whowhen. It checks a table of repeated observations per unit for two signals a
model can exploit without predicting anything: can a row be matched to its unit (re-identification),
and can two rows of one unit be put in time order. The checks run in the compiled core libwhowhen
(see `include/whowhen.h` in the whowhen repository), so Julia gets the same numbers as Python, R and
MATLAB/Octave, bit for bit.

Two shared libraries are needed, both found from the environment at first use:

- `ENV["WHOWHEN_LIB"]`: the path of libwhowhen (`libwhowhen.dylib` / `libwhowhen.so`).
- `ENV["MOJOLEARN_CORE_LIB"]`: the path of the Mojolearn core library the core scores with.

The one entry point is [`report`](@ref).
"""
module Whowhen

using Dates
using JSON3
using Libdl
using Tables

export report, Report

const ABI = 1

# ------------------------------------------------------------------------------------------------
# The library: opened once, at first use.

const _LOCK = ReentrantLock()
const _HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const _REPORT = Ref{Ptr{Cvoid}}(C_NULL)
const _FREE = Ref{Ptr{Cvoid}}(C_NULL)

function _library()
    lock(_LOCK) do
        if _HANDLE[] == C_NULL
            path = get(ENV, "WHOWHEN_LIB", "")
            isempty(path) && error("whowhen: set ENV[\"WHOWHEN_LIB\"] to the path of libwhowhen " *
                                   "(libwhowhen.$(Libdl.dlext))")
            isfile(path) || error("whowhen: WHOWHEN_LIB is $(repr(path)), which is not a file")
            h = Libdl.dlopen(path)
            abi = ccall(Libdl.dlsym(h, :whowhen_abi_version), Int64, ())
            if abi != ABI
                Libdl.dlclose(h)
                error("whowhen: $path has ABI $abi, this package needs $ABI")
            end
            _REPORT[] = Libdl.dlsym(h, :whowhen_report)
            _FREE[] = Libdl.dlsym(h, :whowhen_free)
            _HANDLE[] = h
        end
    end
    return _HANDLE[]
end

function _mojolearn_core()
    path = get(ENV, "MOJOLEARN_CORE_LIB", "")
    isempty(path) && error("whowhen: set ENV[\"MOJOLEARN_CORE_LIB\"] to the path of the Mojolearn " *
                           "core library (libmojolearn_core.$(Libdl.dlext)); the core scores with it")
    isfile(path) || error("whowhen: MOJOLEARN_CORE_LIB is $(repr(path)), which is not a file")
    return path
end

# ------------------------------------------------------------------------------------------------
# Exact floats: "f64:" and the 16 hex digits of the IEEE-754 bits, big-endian.

_f64(x::Real) = "f64:" * string(reinterpret(UInt64, Float64(x)); base=16, pad=16)

_unf64(s::AbstractString) = reinterpret(Float64, parse(UInt64, s[5:end]; base=16))

"""The core's JSON as plain Julia values: objects as `Dict{String,Any}`, arrays as `Vector{Any}`,
null as `nothing`, and every "f64:" string as the exact `Float64` it encodes."""
_decode(x::AbstractString) = startswith(x, "f64:") ? _unf64(x) : String(x)
_decode(x::AbstractDict) = Dict{String,Any}(String(k) => _decode(v) for (k, v) in pairs(x))
_decode(x::AbstractVector) = Any[_decode(v) for v in x]
_decode(x) = x

"""    decode_json(text) -> Dict{String,Any}

Read a report JSON text (the core's output, or a saved `expected.json`) with every "f64:" string
turned into its exact `Float64`."""
decode_json(text::AbstractString) = _decode(JSON3.read(text))

# ------------------------------------------------------------------------------------------------
# Python's str(), which the core hashes for unit labels.

_pystr(x::Bool) = x ? "True" : "False"
_pystr(x::Integer) = string(x)
_pystr(x::AbstractString) = String(x)
_pystr(x::AbstractFloat) = _pyfloat(Float64(x))

"""Python's `repr(float)`: the shortest digits that round-trip (Julia's `repr` gives the same
digits), in fixed notation for exponents -4 < decpt <= 16 and as `1e+16`-style otherwise."""
function _pyfloat(x::Float64)
    isnan(x) && return "nan"
    isinf(x) && return x > 0 ? "inf" : "-inf"
    sign = signbit(x) ? "-" : ""
    x == 0 && return sign * "0.0"
    s = repr(abs(x))                      # e.g. "1.2345e-5", "123.45", "1.0e16"
    mant, ex = occursin('e', s) ? (split(s, 'e')[1], parse(Int, split(s, 'e')[2])) : (s, 0)
    a, b = occursin('.', mant) ? split(mant, '.') : (mant, "")
    digits = a * b
    decpt = length(a) + ex                # value = 0.digits * 10^decpt
    lead = length(digits) - length(lstrip(digits, '0'))
    digits = digits[lead+1:end]
    decpt -= lead
    digits = rstrip(digits, '0')
    isempty(digits) && return sign * "0.0"
    nd = length(digits)
    if decpt <= -4 || decpt > 16
        e = decpt - 1
        m = nd == 1 ? digits : digits[1:1] * "." * digits[2:end]
        return sign * m * "e" * (e < 0 ? "-" : "+") * lpad(string(abs(e)), 2, '0')
    elseif decpt <= 0
        return sign * "0." * "0"^(-decpt) * digits
    elseif decpt >= nd
        return sign * digits * "0"^(decpt - nd) * ".0"
    else
        return sign * digits[1:decpt] * "." * digits[decpt+1:end]
    end
end

# ------------------------------------------------------------------------------------------------
# The inputs, built exactly as whowhen's Python adapter builds them.

_key(x::AbstractString) = String(x)
_key(x::AbstractFloat) = (y = Float64(x); isnan(y) ? NaN : (y == 0 ? 0.0 : y))
_key(x) = x

"""Unit codes 0..n-1 in sorted order of the unit values (numbers by value, text by its UTF-8 bytes)
and the labels, as Python's str() writes them."""
function _unit_codes(col::AbstractVector, name::String)
    n = length(col)
    any(ismissing, col) && throw(ArgumentError("unit column $(repr(name)) has missing values"))
    vals = Vector{Any}(undef, n)
    nstr = 0
    for (i, v) in enumerate(col)
        if v isa AbstractString
            nstr += 1
        elseif v isa Real
            v isa AbstractFloat && isnan(v) &&
                throw(ArgumentError("unit column $(repr(name)) has NaN values"))
        else
            throw(ArgumentError("unit column $(repr(name)) holds a $(typeof(v)); " *
                                "units must be numbers or text"))
        end
        vals[i] = _key(v)
    end
    0 < nstr < n && throw(ArgumentError("unit column $(repr(name)) mixes text and numbers"))
    first_of = Dict{Any,Any}()             # key => the first value seen, for its label
    for (i, v) in enumerate(col)
        haskey(first_of, vals[i]) || (first_of[vals[i]] = v)
    end
    ks = sort!(collect(keys(first_of)))    # String isless is byte order
    index = Dict{Any,Int64}(k => Int64(j - 1) for (j, k) in enumerate(ks))
    codes = Int64[index[v] for v in vals]
    labels = String[_pystr(first_of[k]) for k in ks]
    return codes, labels
end

_tless(a::Float64, b::Float64) = (a < b) || (!isnan(a) && isnan(b))   # NaN last, -0.0 == 0.0
const _NAT = typemin(Int64)
_tless(a::Int64, b::Int64) = a != _NAT && (b == _NAT || a < b)        # NaT last
_tkey(x::Float64) = isnan(x) ? NaN : (x == 0 ? 0.0 : x)
_tkey(x::Int64) = x

"""The rows in the order whowhen's Panel leaves them: with a time column, repeated (unit, time)
rows dropped (the first kept) and the rest stably sorted by (unit, time); without one, stably sorted
by unit."""
function _panel_order(codes::Vector{Int64}, t)
    n = length(codes)
    if t === nothing
        return sort(collect(1:n); alg=MergeSort, by=i -> codes[i])
    end
    seen = Set{Tuple{Int64,eltype(t)}}()
    keep = Int[]
    for i in 1:n
        k = (codes[i], _tkey(t[i]))
        if !(k in seen)
            push!(seen, k)
            push!(keep, i)
        end
    end
    lt = (a, b) -> codes[a] < codes[b] || (codes[a] == codes[b] && _tless(t[a], t[b]))
    return sort(keep; alg=MergeSort, lt=lt)
end

function _to_datetime(v, name)
    v isa DateTime && return v
    v isa Date && return DateTime(v)
    if v isa AbstractString
        s = replace(strip(String(v)), ' ' => 'T')
        try
            return DateTime(s)
        catch
            throw(ArgumentError("time column $(repr(name)): cannot read $(repr(v)) as an " *
                                "ISO 8601 date and time"))
        end
    end
    throw(ArgumentError("time column $(repr(name)) holds a $(typeof(v))"))
end

_ns(dt::DateTime) = Base.checked_mul(Int64(Dates.value(dt - DateTime(1970))), Int64(1_000_000))

"""The time column as Float64 values, or (for dates, date-times and ISO 8601 text) as Int64
nanoseconds since 1970-01-01 UTC with missing as NaT. Returns (values, datetime)."""
function _time_values(col::AbstractVector, name::String)
    T = nonmissingtype(eltype(col))
    if T === Union{} || T <: Real || all(v -> ismissing(v) || v isa Real, col)
        return Float64[ismissing(v) ? NaN : Float64(v) for v in col], false
    end
    return Int64[ismissing(v) ? _NAT : _ns(_to_datetime(v, name)) for v in col], true
end

function _event_values(col::AbstractVector, name::String)
    out = Vector{Float64}(undef, length(col))
    for (i, v) in enumerate(col)
        if ismissing(v)
            out[i] = NaN
        elseif v isa Real
            out[i] = Float64(v)
        else
            throw(ArgumentError("event column $(repr(name)) holds a $(typeof(v)); it must be " *
                                "numeric or logical"))
        end
    end
    return out
end

"""A column as float64: numbers (and logicals as 0/1) as they are, missing as NaN; anything else as
codes in order of first appearance, equal values with equal codes, missing as NaN."""
function _column_values(col::AbstractVector)
    T = nonmissingtype(eltype(col))
    if T === Union{} || T <: Real
        return Float64[ismissing(v) ? NaN : Float64(v) for v in col], true
    end
    codes = Dict{Any,Float64}()
    out = Vector{Float64}(undef, length(col))
    for (i, v) in enumerate(col)
        if ismissing(v) || v === nothing || (v isa AbstractFloat && isnan(v))
            out[i] = NaN
        else
            out[i] = get!(codes, _key(v), Float64(length(codes)))
        end
    end
    return out, false
end

# Horizon -----------------------------------------------------------------------------------------

const _NS_PER = Dict{String,Int64}(
    "ns" => 1, "nanosecond" => 1, "nanoseconds" => 1,
    "us" => 1_000, "µs" => 1_000, "microsecond" => 1_000, "microseconds" => 1_000,
    "ms" => 1_000_000, "millisecond" => 1_000_000, "milliseconds" => 1_000_000,
    "s" => 1_000_000_000, "sec" => 1_000_000_000, "second" => 1_000_000_000,
    "seconds" => 1_000_000_000,
    "m" => 60_000_000_000, "min" => 60_000_000_000, "minute" => 60_000_000_000,
    "minutes" => 60_000_000_000,
    "h" => 3_600_000_000_000, "hr" => 3_600_000_000_000, "hour" => 3_600_000_000_000,
    "hours" => 3_600_000_000_000,
    "d" => 86_400_000_000_000, "day" => 86_400_000_000_000, "days" => 86_400_000_000_000,
    "w" => 604_800_000_000_000, "week" => 604_800_000_000_000, "weeks" => 604_800_000_000_000,
)
const _VARIABLE = Set(["M", "Y", "y", "month", "months", "year", "years", "Q", "q", "quarter",
                       "quarters"])

function _refuse_variable(text)
    throw(ArgumentError("horizon $(repr(text)): months and years are refused because their " *
                        "length varies; give days or weeks"))
end

"""Nanoseconds of a duration written like pandas.Timedelta: "45s", "90min", "12h", "30D", "2W",
"500ms", "1h30min"."""
function _parse_duration(text::AbstractString)
    s = strip(text)
    neg = startswith(s, "-")
    s = lstrip(s, ['+', '-'])
    total = Int128(0)
    pos = 1
    re = r"\G\s*(\d*\.?\d+)\s*([A-Za-zµ]+)\s*"
    while pos <= ncodeunits(s)
        m = match(re, s, pos)
        m === nothing && throw(ArgumentError("horizon $(repr(text)): give a number and a unit, " *
                                             "for example \"12h\", \"30D\" or \"90min\""))
        num, unit = m.captures[1], m.captures[2]
        unit in _VARIABLE && _refuse_variable(text)
        u = get(_NS_PER, unit, get(_NS_PER, lowercase(unit), nothing))
        u === nothing && throw(ArgumentError("horizon $(repr(text)): unknown unit $(repr(unit))"))
        ip, fp = occursin('.', num) ? split(num, '.') : (num, "")
        mant = parse(Int128, isempty(ip * fp) ? "0" : ip * fp)
        total += div(mant * u, Int128(10)^length(fp), RoundNearest)
        pos += ncodeunits(m.match)
    end
    return Int64(neg ? -total : total)
end

function _period_ns(p::Dates.Period)
    (p isa Dates.Month || p isa Dates.Year || p isa Dates.Quarter) && _refuse_variable(string(p))
    return Dates.value(convert(Nanosecond, p))
end
_period_ns(p::Dates.CompoundPeriod) = sum(_period_ns, p.periods; init=Int64(0))

"""The horizon in the time column's scale (nanoseconds for a datetime column), as Float64."""
function _horizon_value(h, datetime::Bool, time_name)
    if datetime
        h isa Real && throw(ArgumentError(
            "time column $(repr(time_name)) is a datetime, so offsets need a unit, for example " *
            "\"6h\" or \"30D\"; got $(repr(h))"))
        h isa AbstractString && return Float64(_parse_duration(h))
        h isa Union{Dates.Period,Dates.CompoundPeriod} && return Float64(_period_ns(h))
        throw(ArgumentError("horizon must be text such as \"12h\" or a Dates.Period; got $(typeof(h))"))
    end
    h isa Real && return Float64(h)
    if h isa AbstractString
        v = tryparse(Float64, strip(h))
        v === nothing && throw(ArgumentError("could not convert string to float: $(repr(h))"))
        return v
    end
    throw(ArgumentError("time column $(repr(time_name)) is numeric, so the horizon is a number " *
                        "in its scale; got $(typeof(h))"))
end

_horizon_text(h::AbstractString) = String(h)
_horizon_text(h::Real) = _pystr(h)
_horizon_text(h) = string(h)

# Features ----------------------------------------------------------------------------------------

_names(v) = String[string(x) for x in v]

function _features_json(f)
    f === nothing && return nothing
    if f isa AbstractDict
        ks = collect(keys(f))
        f isa Dict && sort!(ks; by=string)        # a plain Dict has no order: sort its keys
        return [string(k) => _names(f[k]) for k in ks]
    end
    if f isa AbstractVector && !isempty(f) && all(x -> x isa Pair, f)
        return [string(first(p)) => _names(last(p)) for p in f]
    end
    f isa AbstractVector && return _names(f)
    f isa Union{AbstractString,Symbol} && return [string(f)]
    throw(ArgumentError("features must be nothing, a vector of column names, or name => names " *
                        "pairs; got $(typeof(f))"))
end

# The request JSON, written in the Python adapter's member order ----------------------------------

_json(io, ::Nothing) = print(io, "null")
_json(io, x::Bool) = print(io, x ? "true" : "false")
_json(io, x::Integer) = print(io, x)
_json(io, x::AbstractString) = print(io, JSON3.write(String(x)))
function _json(io, x::AbstractVector{<:Pair})
    print(io, "{")
    for (i, p) in enumerate(x)
        i > 1 && print(io, ", ")
        _json(io, string(first(p)))
        print(io, ": ")
        _json(io, last(p))
    end
    print(io, "}")
end
function _json(io, x::AbstractVector)
    print(io, "[")
    for (i, v) in enumerate(x)
        i > 1 && print(io, ", ")
        _json(io, v)
    end
    print(io, "]")
end

_request(members::AbstractVector{<:Pair}) = sprint(_json, members)

# ------------------------------------------------------------------------------------------------
# The report.

"""
    Report

What [`report`](@ref) returns. `r.data` is the core's report as a `Dict{String,Any}` with every
float decoded to its exact `Float64` (members `"scorer"`, `"info"`, `"skipped"` and one per check
that ran: `"pair_tests"`, `"by_gap"`, `"importance"`, `"record_wise"`, `"temporal_split"`,
`"out_of_time"`, `"time_only"`). `r["info"]`, `keys(r)` and `haskey(r, k)` reach into it. Offsets
(`info.offset`, `by_gap[].gap_lo/gap_hi`) are in the time column's scale: nanoseconds for a
datetime column (`r.datetime`). `r.text` is the core's JSON as it came.
"""
struct Report
    data::Dict{String,Any}
    text::String
    datetime::Bool
end

Base.getindex(r::Report, k::AbstractString) = r.data[k]
Base.haskey(r::Report, k::AbstractString) = haskey(r.data, k)
Base.keys(r::Report) = keys(r.data)
Base.get(r::Report, k::AbstractString, default) = get(r.data, k, default)

"""
    report(table; unit, time=nothing, event=nothing, features=nothing, horizon=nothing,
           repeats=3, random=false, n_pairs=20000) -> Report

Run every whowhen check the table supports, in the compiled core.

- `table`: any Tables.jl table, one row per observation. Columns other than `unit`, `time` and
  `event` are the candidate features, in the table's order: numeric and logical columns as their
  values (missing as NaN), any other column (text, categories) as codes.
- `unit`: the column naming the unit (numbers or text, no missing values).
- `time`: the column giving when the row was observed, or `nothing` when rows are not ordered in
  time. Numbers are used in their own scale; `Date`, `DateTime` and ISO 8601 text
  (`"2024-01-01T06:00:00"`) make it a datetime column, timed in nanoseconds since 1970 UTC.
- `event`: a column that is nonzero where the event happens (missing counts as 0).
- `features`: `nothing` (every numeric column, no column importance), `["whowhenall"]` (every
  numeric column, each ranked), a vector of names (only those, each ranked), or named sets checked
  side by side as an ordered dictionary or a vector of `name => names` pairs, kept in that order. A
  plain `Dict` has no order, so its keys are sorted.
- `horizon`: for forecasting tasks, how far ahead the event is predicted, in the time column's
  scale: a number, or for a datetime column text with a unit (`"45s"`, `"90min"`, `"12h"`, `"30D"`,
  `"2W"`, `"500ms"`, `"10us"`, `"1ns"`) or a `Dates.Period`. Months and years are refused because
  their length varies.
- `repeats`: how many times every check is run.
- `random`: draw held-out units at random instead of the fixed groups; a fresh seed in `[0, 2^31)`
  is drawn and recorded in the report.
- `n_pairs`: the most row pairs each run uses.

Unit labels are written as Python's `str()` writes them (`17`, `"p017"`, `17.0`), because the fixed
unit groups hash that text; integers, text, logicals and `Float64` follow it exactly, while other
float types are widened to `Float64` first (Python would print a `float32` with its own digits).
"""
function report(table; unit, time=nothing, event=nothing, features=nothing, horizon=nothing,
                repeats::Integer=3, random::Bool=false, n_pairs::Integer=20000)
    Tables.istable(table) || throw(ArgumentError("report needs a Tables.jl table; got $(typeof(table))"))
    cols = Tables.columns(table)
    names = String[string(c) for c in Tables.columnnames(cols)]
    unit_name = string(unit)
    time_name = time === nothing ? nothing : string(time)
    event_name = event === nothing ? nothing : string(event)
    for c in (unit_name, time_name, event_name)
        c !== nothing && !(c in names) && throw(KeyError("column '$c' is not in the table"))
    end
    getcol(name) = collect(Tables.getcolumn(cols, Symbol(name)))

    codes, labels = _unit_codes(getcol(unit_name), unit_name)
    t_all, datetime = time_name === nothing ? (nothing, false) : _time_values(getcol(time_name), time_name)
    order = _panel_order(codes, t_all)
    n = length(order)

    unit_arr = codes[order]
    t_arr = t_all === nothing ? nothing : t_all[order]
    e_arr = event_name === nothing ? nothing : _event_values(getcol(event_name), event_name)[order]
    colnames = String[]
    numeric = Bool[]
    arrays = Vector{Float64}[]
    for c in names
        c in (unit_name, time_name, event_name) && continue
        v, isnum = _column_values(getcol(c)[order])
        push!(colnames, c)
        push!(numeric, isnum)
        push!(arrays, v)
    end

    blob = UInt8[]
    offsets = zeros(Int64, length(labels) + 1)
    for (k, s) in enumerate(labels)
        append!(blob, codeunits(s))
        offsets[k+1] = length(blob)
    end
    push!(blob, 0x00)

    hz = horizon === nothing ? nothing :
         (time_name === nothing ? throw(ArgumentError("an offset or a horizon needs a time column")) :
          _horizon_value(horizon, datetime, time_name))
    seed = random ? rand(0:(2^31 - 1)) : 0
    mojolearn = _mojolearn_core()
    members = Pair{String,Any}[
        "unit_name" => unit_name, "time_name" => time_name, "event_name" => event_name,
        "datetime" => datetime,
        "columns" => [["name" => n_, "numeric" => b] for (n_, b) in zip(colnames, numeric)],
        "features" => _features_json(features), "repeats" => Int(repeats), "random" => random,
        "seed" => seed, "n_pairs" => Int(n_pairs), "mojolearn" => mojolearn]
    if hz !== nothing
        push!(members, "horizon" => _f64(hz))
        push!(members, "horizon_text" => _horizon_text(horizon))
    end
    req = _request(members)

    _library()
    ptrs = isempty(arrays) ? Ptr{Float64}[C_NULL] : Ptr{Float64}[pointer(a) for a in arrays]
    out_ptr = Ref{Ptr{UInt8}}(C_NULL)
    out_len = Ref{Int64}(0)
    t_buf = t_arr === nothing ? Float64[] : t_arr
    e_buf = e_arr === nothing ? Float64[] : e_arr
    code = GC.@preserve req blob offsets unit_arr t_buf e_buf arrays ptrs begin
        ccall(_REPORT[], Int64,
              (Ptr{UInt8}, Int64, Int64, Ptr{Int64}, Ptr{UInt8}, Ptr{Int64}, Int64, Ptr{Cvoid},
               Ptr{Float64}, Ptr{Ptr{Float64}}, Int64, Ptr{Ptr{UInt8}}, Ptr{Int64}),
              pointer(req), ncodeunits(req), n, pointer(unit_arr), pointer(blob), pointer(offsets),
              length(labels), t_arr === nothing ? C_NULL : Ptr{Cvoid}(pointer(t_buf)),
              e_arr === nothing ? Ptr{Float64}(C_NULL) : pointer(e_buf), pointer(ptrs),
              length(arrays), out_ptr, out_len)
    end
    text = try
        out_ptr[] == C_NULL ? "" : unsafe_string(out_ptr[], out_len[])
    finally
        out_ptr[] == C_NULL || ccall(_FREE[], Int64, (Ptr{UInt8},), out_ptr[])
    end
    code == 0 || _refusal(text)
    return Report(decode_json(text), text, datetime)
end

function _refusal(text::AbstractString)
    kind, msg = occursin(": ", text) ? split(text, ": "; limit=2) : ("", text)
    kind == "ValueError" && throw(ArgumentError(msg))
    kind == "KeyError" && throw(KeyError(msg))
    kind == "TypeError" && throw(ArgumentError("TypeError: " * msg))
    error("whowhen: " * text)
end

# ------------------------------------------------------------------------------------------------
# Showing a report.

const _TITLES = ("reidentification" => "re-identification test (AUC; 0.5 = no signal)",
                 "time_order" => "time-order test (AUC; 0.5 = no signal)",
                 "placebo" => "placebo test: the time-order test with the later row taken from a " *
                              "different unit")

_cell(x::Float64) = isnan(x) ? "NaN" : string(round(x; digits=3))
_cell(::Nothing) = ""
_cell(x::AbstractVector) = join(map(_cell, x), ", ")
_cell(x) = string(x)

function _offset_text(x, datetime::Bool)
    x isa Float64 || return _cell(x)
    datetime || return _cell(x)
    isfinite(x) || return _cell(x)
    p = Dates.canonicalize(Dates.CompoundPeriod(Nanosecond(round(Int64, x))))
    return isempty(p.periods) ? "0 seconds" : string(p)
end

"""Rows (ordered JSON objects) as an aligned text table; `fix(row)` rewrites a row first."""
function _table(io, rows; fix=identity, limit=typemax(Int))
    isempty(rows) && return
    rs = [fix(Pair{String,Any}[String(k) => _decode(v) for (k, v) in pairs(r)])
          for r in collect(rows)[1:min(length(rows), limit)]]
    cols = first.(rs[1])
    cells = [[_cell(Dict(r)[c]) for c in cols] for r in rs]
    w = [max(length(c), maximum(length(row[j]) for row in cells)) for (j, c) in enumerate(cols)]
    println(io, join((lpad(c, w[j]) for (j, c) in enumerate(cols)), "  "))
    for row in cells
        println(io, join((lpad(x, w[j]) for (j, x) in enumerate(row)), "  "))
    end
end

const _SPLITS = Dict{Any,String}(nothing => "a random half of each test unit's rows is tested",
                                 "chronological" => "the later half of each test unit's rows is tested",
                                 "calendar" => "rows after a cut in time are tested, earlier rows " *
                                               "are trained on")

const _PARTS = Dict(:record_wise => "record-wise vs subject-wise validation",
                    :temporal_split => "within-unit temporal split",
                    :out_of_time => "out-of-time validation")

function _follow_up(io, info)
    n = get(info, :rows_without_follow_up, nothing)
    (n === nothing || n == 0) && return
    println(io, "  $n rows left out: their unit's record ends before the horizon does")
end

_sgn(x) = (x isa Float64 && x >= 0 ? "+" : "") * _cell(x)

function Base.show(io::IO, ::MIME"text/plain", r::Report)
    raw = JSON3.read(r.text)
    i = raw.info
    seedtxt = i.random ? " (random, seed $(i.seed))" : ""
    println(io, "whowhen report: $(i.n_units) units, $(length(i.features)) columns checked, " *
                "$(i.repeats) repeats$seedtxt")
    off = get(i, :offset, nothing)
    if off !== nothing
        a, b = (_offset_text(_decode(x), r.datetime) for x in off)
        println(io, "rows of a pair are $a to $b apart (chosen from the data)")
    end
    if haskey(i, :matched_on)
        m = join(i.matched_on, ", ")
        println(io, "re-identification controls are matched on: ",
                isempty(m) ? "nothing (no time, event or group column)" : m)
    end
    sc = raw.scorer
    p = get(sc, :params, Dict())
    println(io, "scorer: $(sc.name)", haskey(p, :version) ? " $(p.version)" : "")
    pt = get(raw, :pair_tests, nothing)
    if pt !== nothing
        for (kind, title) in _TITLES
            rows = get(pt, Symbol(kind), nothing)
            rows === nothing && continue
            println(io)
            println(io, title)
            _table(io, rows)
        end
    end
    bg = get(raw, :by_gap, nothing)
    if bg !== nothing
        println(io)
        println(io, "results by time gap between the two rows")
        _table(io, bg; fix=function (row)
            d = Dict(row)
            gap = "$(d["gap_name"]): $(_offset_text(d["gap_lo"], r.datetime)) to " *
                  "$(_offset_text(d["gap_hi"], r.datetime))"
            out = Pair{String,Any}["test" => d["test"], "gap" => gap]
            append!(out, [k => v for (k, v) in row if !(k in ("test", "gap_name", "gap_lo", "gap_hi"))])
            out
        end)
    end
    imp = get(raw, :importance, nothing)
    if imp !== nothing
        for (kind, rows) in pairs(imp)
            println(io)
            println(io, "column importance, ", replace(Dict(_TITLES)[String(kind)],
                                                      " (AUC; 0.5 = no signal)" => ""))
            _table(io, rows; limit=10)
        end
    end
    for part in (:record_wise, :temporal_split, :out_of_time)
        res = get(raw, part, nothing)
        res === nothing && continue
        for (name, v) in pairs(res)
            println(io)
            length(res) > 1 && println(io, "columns: $name")
            vi = v.info
            println(io, "$(_PARTS[part]) ($(v.repeats) repeats, split: " *
                        "$(get(_SPLITS, get(vi, :time_split, nothing), "?")), scorer: $(v.scorer.name))")
            println(io, "  AUC record-wise  ", _cell(_decode(v.auc_record_wise)))
            println(io, "  AUC subject-wise ", _cell(_decode(v.auc_subject_wise)))
            println(io, "  gap              ", _sgn(_decode(v.gap)), "  [", _sgn(_decode(v.lo)),
                    ", ", _sgn(_decode(v.hi)), "]")
            _follow_up(io, vi)
            get(vi, :labels_settled_by_cut, false) == true &&
                println(io, "  training rows from before the cut are used only if their " *
                            "horizon has passed by the cut")
        end
    end
    to = get(raw, :time_only, nothing)
    if to !== nothing
        for (name, v) in pairs(to)
            println(io)
            length(to) > 1 && println(io, "columns: $name")
            println(io, "time-only baseline ($(v.repeats) repeats, units held out, scorer: " *
                        "$(v.scorer.name))")
            _table(io, v.table)
            println(io, "  features add ", _sgn(_decode(v.gain)), " [", _sgn(_decode(v.gain_lo)),
                    ", ", _sgn(_decode(v.gain_hi)), "] to time alone")
            _follow_up(io, v.info)
        end
    end
    sk = get(raw, :skipped, nothing)
    if sk !== nothing && !isempty(sk)
        println(io)
        println(io, "not run:")
        for (k, v) in pairs(sk)
            println(io, "  $k: $v")
        end
    end
end

function Base.show(io::IO, r::Report)
    i = r.data["info"]
    ran = [k for k in ("pair_tests", "by_gap", "importance", "record_wise", "temporal_split",
                       "out_of_time", "time_only") if haskey(r.data, k)]
    print(io, "Whowhen.Report($(i["n_units"]) units; ran ", join(ran, ", "), ")")
end

end # module
