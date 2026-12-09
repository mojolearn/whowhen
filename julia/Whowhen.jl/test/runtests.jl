# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
using Test
using Whowhen
using CSV
using DataFrames
using Dates
using JSON3

const W = Whowhen

"""Every member that differs between two decoded reports, as paths. Float64 compares with ===, so
NaN equals NaN and -0.0 differs from 0.0."""
function differences(a, b, path="", out=String[])
    if a isa AbstractDict && b isa AbstractDict
        for k in union(keys(a), keys(b))
            if !haskey(a, k) || !haskey(b, k)
                push!(out, "$path.$k: only in $(haskey(a, k) ? "got" : "expected")")
            else
                differences(a[k], b[k], "$path.$k", out)
            end
        end
    elseif a isa AbstractVector && b isa AbstractVector
        if length(a) != length(b)
            push!(out, "$path: length $(length(a)) != $(length(b))")
        else
            for i in eachindex(a)
                differences(a[i], b[i], "$path[$i]", out)
            end
        end
    elseif a isa Float64 && b isa Float64
        a === b || push!(out, "$path: $a ($(W._f64(a))) != $b ($(W._f64(b)))")
    elseif !(typeof(a) == typeof(b) && isequal(a, b))
        push!(out, "$path: $(repr(a)) != $(repr(b))")
    end
    return out
end

_features(f::Nothing) = nothing
_features(f::JSON3.Object) = [String(k) => String[string(x) for x in v] for (k, v) in pairs(f)]
_features(f::AbstractVector) = String[string(x) for x in f]

@testset "Whowhen" begin

@testset "inputs, no library needed" begin
    # Python's str(float)
    for (x, s) in [(17.0, "17.0"), (1.5, "1.5"), (-0.0, "-0.0"), (0.1, "0.1"), (1e15, "1000000000000000.0"),
                   (1e16, "1e+16"), (0.0001, "0.0001"), (1e-5, "1e-05"), (5e-324, "5e-324"),
                   (1.2345678901234568e17, "1.2345678901234568e+17"), (123.45, "123.45"),
                   (-2.5e-7, "-2.5e-07"), (1e22, "1e+22"), (NaN, "nan"), (-Inf, "-inf")]
        @test W._pystr(x) == s
    end
    @test W._pystr(17) == "17"
    @test W._pystr(true) == "True"
    @test W._pystr("p017") == "p017"

    # exact floats
    @test W._f64(0.05) == "f64:3fa999999999999a"
    @test W._unf64("f64:3fa999999999999a") === 0.05
    @test W._unf64(W._f64(-0.0)) === -0.0
    @test isnan(W._unf64(W._f64(NaN)))
    d = W.decode_json("""{"a": ["f64:3ff0000000000000", 2, null, "x"], "b": {"c": "f64:8000000000000000"}}""")
    @test d["a"][1] === 1.0 && d["a"][2] === 2 && d["a"][3] === nothing && d["a"][4] == "x"
    @test d["b"]["c"] === -0.0

    # unit codes in sorted order, by bytes for text
    codes, labels = W._unit_codes(["b", "a", "é", "B", "a"], "u")
    @test labels == ["B", "a", "b", "é"]
    @test codes == [2, 1, 3, 0, 1]
    codes, labels = W._unit_codes([3.0, 1.0, 3.0], "u")
    @test labels == ["1.0", "3.0"] && codes == [1, 0, 1]
    @test_throws ArgumentError W._unit_codes(["a", missing], "u")

    # time and horizon
    t, dt = W._time_values(["2024-01-01T06:00:00", missing], "t")
    @test dt && t[1] == 1704088800 * 10^9 && t[2] == typemin(Int64)
    @test W._time_values([Date(1970, 1, 2)], "t")[1] == [86_400 * 10^9]

    # the horizon goes as the user wrote it; the core reads it
    @test W._request(W._horizon_members("12h", true, "t")) == """{"horizon": "12h"}"""
    @test W._request(W._horizon_members(12, false, "t")) == """{"horizon": "f64:4028000000000000"}"""
    @test W._request(W._horizon_members(Hour(12), true, "t")) ==
          "{\"horizon\": \"f64:42c3a52453c00000\", \"horizon_value\": \"f64:42c3a52453c00000\", " *
          "\"horizon_text\": \"12 hours\"}"
    @test W._unf64(last(W._horizon_members(Hour(12), true, "t")[1])) === 4.32e13
    @test W._unf64(last(W._horizon_members(Hour(1) + Minute(30), true, "t")[1])) === 5.4e12
    @test_throws ArgumentError W._horizon_members(Month(1), true, "t")
    @test_throws ArgumentError W._horizon_members(Hour(12), false, "t")

    # columns: text as codes in order of first appearance, missing as NaN
    v, num = W._column_values(["b", missing, "a", "b"])
    @test !num && v[1] === 0.0 && isnan(v[2]) && v[3] === 1.0 && v[4] === 0.0
    v, num = W._column_values([1, missing, true])
    @test num && v[1] === 1.0 && isnan(v[2]) && v[3] === 1.0

    # features and the request
    @test W._request(Pair{String,Any}["f" => W._features_json(Dict("b" => [:x], "a" => ["y"]))]) ==
          """{"f": {"a": ["y"], "b": ["x"]}}"""
    @test W._request(Pair{String,Any}["f" => W._features_json(["b" => ["x"], "a" => ["y"]])]) ==
          """{"f": {"b": ["x"], "a": ["y"]}}"""
    @test W._request(Pair{String,Any}["f" => W._features_json(nothing), "g" => true]) ==
          """{"f": null, "g": true}"""
end

@testset "cite" begin
    if !isempty(get(ENV, "WHOWHEN_LIB", ""))
        c = W.cite()
        @test occursin("doi           = {10.48550/arXiv.2611.34493}", c)
        @test occursin("@software{whowhen_software,", c)
        @test !occursin("@VERSION@", c)
    end
end

@testset "shared cases" begin
    lib = get(ENV, "WHOWHEN_LIB", "")
    core = get(ENV, "MOJOLEARN_CORE_LIB", "")
    cases = get(ENV, "WHOWHEN_CASES", normpath(joinpath(@__DIR__, "..", "..", "..", "tests", "cases")))
    if isempty(lib) || isempty(core)
        @info "skipping the shared cases: set WHOWHEN_LIB and MOJOLEARN_CORE_LIB to run them"
        @test_skip false
    elseif !isdir(cases)
        @info "skipping the shared cases: $cases is not a directory (set WHOWHEN_CASES)"
        @test_skip false
    else
        names = sort([d for d in readdir(cases) if isfile(joinpath(cases, d, "expected.json"))])
        @test !isempty(names)
        for name in names
            @testset "$name" begin
                dir = joinpath(cases, name)
                args = JSON3.read(read(joinpath(dir, "args.json"), String))
                df = DataFrame(CSV.File(joinpath(dir, "table.csv"); stringtype=String, pool=false))
                for c in args.datetime_columns
                    col = df[!, c]
                    eltype(col) <: Union{Missing,DateTime} ||
                        (df[!, c] = [ismissing(x) ? missing : DateTime(string(x)) for x in col])
                end
                kw = (unit=args.unit, time=args.time, event=args.event,
                      features=_features(args.features),
                      horizon=get(args, :horizon, nothing), repeats=args.repeats,
                      random=args.random, n_pairs=args.n_pairs)
                r = report(df; kw...)
                expected = W.decode_json(read(joinpath(dir, "expected.json"), String))
                diff = differences(r.data, expected)
                isempty(diff) || @info "$name differs" first(diff, 20)
                @test isempty(diff)
                @test haskey(expected, "text")
                @test sprint(show, MIME("text/plain"), r) == get(expected, "text", nothing)
            end
        end
    end
end

end
