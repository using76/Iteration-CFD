// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

// Read by build.rs. From the text of a kernel of rust/cuda, a function of one
// lane, the text of a function of many blocks at once, by moving its statements
// and not by writing any: shim/whole.h has what they stand on. Two shapes:
//
//   [consts] const int c = TID; if (c >= n) return; BODY
// is a loop of c over the launch's lanes, and
//   [T acc = 0;] for (int i = TID; i < n; i += stride) BODY  acc = blockSum_(acc); ...
// goes row by row, each lane's own variables in arrays; the sum over the lanes
// has the tree of the source. What has neither shape has no whole, and runs
// lane by lane.

use std::fmt::Write as _;

/// Kernels with a twin written by hand, and the unit each file of cpu/shim is for.
/// Tried so and no faster than their wholes: cmgGather, fvReconstruct,
/// fldCorrectBcScalar and fldCorrectBcVector.
const TWINS: &[(&str, &str, &[&str])] = &[
    ("krylov", "cmg_twins.h", &["cmgDown", "cmgRestrict", "cmgUp", "cmgLast", "cmgTail", "cmgLastDot", "cmgDirection"]),
];
/// Kernels of one block whose loops, each with a barrier behind it, are shared
/// out over the lanes: one lane does all of each loop.
const ALONE: &[&str] = &["amgCoarseSolve", "amgCoarseLu", "cmgCoarsenTail", "cmgTail"];

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The pieces of a text, words apart from the rest.
fn pieces(t: &str) -> Vec<&str> {
    let (mut all, mut from) = (Vec::new(), 0);
    let mut was: Option<bool> = None;
    for (at, c) in t.char_indices() {
        if was.is_some_and(|w| w != is_word(c) || !w) {
            all.push(&t[from..at]);
            from = at;
        }
        was = Some(is_word(c));
    }
    all.push(&t[from..]);
    all
}
fn has(t: &str, names: &[&str]) -> bool {
    pieces(t).iter().any(|p| names.contains(p))
}
/// `name` as a variable, not as a member of something.
fn put_for(t: &str, name: &str, new: &str) -> String {
    let mut out = String::new();
    for p in pieces(t) {
        let member = out.trim_end().ends_with('.') || out.trim_end().ends_with("->");
        out += if p == name && !member { new } else { p };
    }
    out
}
/// The end of what the bracket at `at` opens.
fn closed(t: &str, at: usize) -> Option<usize> {
    let mut depth = 0;
    for (k, c) in t[at..].char_indices() {
        match c {
            '(' | '{' | '[' => depth += 1,
            ')' | '}' | ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(at + k + 1);
                }
            }
            _ => {}
        }
    }
    None
}
/// `t` at the first of `by` that stands in no bracket.
fn cut<'a>(t: &'a str, by: &str) -> Option<(&'a str, &'a str)> {
    let mut depth = 0;
    for (k, c) in t.char_indices() {
        if depth == 0 && t[k..].starts_with(by) {
            return Some((&t[..k], &t[k + by.len()..]));
        }
        depth += match c { '(' | '{' | '[' => 1, ')' | '}' | ']' => -1, _ => 0 };
    }
    None
}
fn starts(t: &str, word: &str) -> bool {
    t.strip_prefix(word).is_some_and(|r| !r.starts_with(is_word))
}
/// The first statement of `t`, whole, and the rest.
fn statement(t: &str) -> Option<(&str, &str)> {
    let t = t.trim_start();
    let end = if t.starts_with('{') {
        closed(t, 0)?
    } else if starts(t, "if") || starts(t, "for") || starts(t, "while") {
        let head = closed(t, t.find('(')?)?;
        let mut end = t.len() - statement(&t[head..])?.1.len();
        if starts(t, "if") && starts(t[end..].trim_start(), "else") {
            let other = t.len() - t[end..].trim_start().len() + 4;
            end = t.len() - statement(&t[other..])?.1.len();
        }
        end
    } else {
        cut(t, ";")?.0.len() + 1
    };
    Some((&t[..end], &t[end..]))
}
/// `if (cond) then` without an else.
fn an_if(s: &str) -> Option<(&str, &str)> {
    let head = starts(s, "if").then(|| closed(s, s.find('(')?)).flatten()?;
    let (then, rest) = statement(&s[head..])?;
    rest.trim().is_empty().then(|| (s[s.find('(').unwrap() + 1..head - 1].trim(), then.trim()))
}
fn tight(t: &str) -> String {
    t.split_whitespace().collect()
}

const TID: &str = "(blockIdx.x*blockDim.x+threadIdx.x)";
/// The shim's sums over a block's lanes (whole.h) for those of the sources.
const TREES: [(&str, &str); 3] = [("blockSum_", "sumOfLanes"), ("mgBlockSum", "sumOfLanes"), ("blockMax_", "mostOfLanes")];

/// A kernel's text at work: `users` are the functions that ask which lane it is.
struct Kernel<'a> {
    name: &'a str,
    params: &'a str,
    body: &'a str,
    users: &'a [String],
}

impl Kernel<'_> {
    fn asks_lane(&self, t: &str) -> bool {
        has(t, &["threadIdx", "blockIdx"]) || pieces(t).iter().any(|p| self.users.iter().any(|u| u == p))
    }
    /// The same for every lane, and may stand before the loops.
    fn common(&self, s: &str) -> bool {
        !self.asks_lane(s) && (starts(s, "const") || an_if(s).is_some_and(|(_, then)| tight(then) == "return;"))
    }
    /// Does the text write a parameter that each lane has a copy of?
    fn writes_own(&self, t: &str) -> bool {
        let own = self.params.split(',').filter(|p| !p.contains(['*', '['])).filter_map(|p| pieces(p).into_iter().rfind(|w| w.starts_with(is_word)));
        let p: Vec<&str> = pieces(t).into_iter().filter(|p| !p.trim().is_empty()).collect();
        own.into_iter().any(|name| {
            (0..p.len()).filter(|k| p[*k] == name).any(|k| {
                let next = |i: usize| p.get(k + i).copied().unwrap_or("");
                let sets = next(1) == "=" && next(2) != "=" || ["+", "-", "*", "/", "|", "&"].contains(&next(1)) && next(2) == "=" || ["+", "-"].contains(&next(1)) && next(1) == next(2);
                sets || k > 1 && ["++", "--", "(&", ",&"].contains(&format!("{}{}", p[k - 2], p[k - 1]).as_str())
            })
        })
    }

    /// A loop over the lanes of many blocks.
    fn each_lane(&self) -> Option<String> {
        let (mut rest, mut before) = (self.body, String::new());
        let index = loop {
            let (s, r) = statement(rest)?;
            rest = r;
            let t = tight(s);
            let of = |ty: &str| t.strip_prefix("const").and_then(|d| d.strip_prefix(ty)).and_then(|d| d.split_once('='));
            if let Some((name, _)) = of("oflabel").or(of("int")).filter(|(_, v)| v.replace("(oflabel)", "") == format!("{TID};")) {
                break name.to_string();
            }
            if t == ";" {
                continue;
            }
            if !self.common(s) {
                return None;
            }
            before += s;
        };
        if self.asks_lane(rest) || self.writes_own(rest) || has(rest, &["return"]) && rest.contains("[&") {
            return None;
        }
        // The gate is the loop's end, and what it asks beside stays.
        let mut end = "theSpan.to".to_string();
        let mut also = String::new();
        let (first, then) = statement(rest)?;
        if let Some((cond, what)) = an_if(first) {
            let (a, more) = cut(cond, "||").map_or((cond, None), |(a, b)| (a, Some(b)));
            let bound = |by: &str| a.strip_prefix(index.as_str()).and_then(|b| b.trim_start().strip_prefix(by)).filter(|e| !e.starts_with('=') && !e.contains("&&") && !has(e, &[index.as_str()]));
            if let Some(e) = bound(">=").filter(|_| tight(what) == "return;") {
                end = format!("least(theSpan.to, {e})");
                also = more.map(|m| format!("if ({m}) return;")).unwrap_or_default();
                rest = then;
            } else if let Some(e) = bound("<").filter(|_| more.is_none() && then.trim().is_empty()) {
                end = format!("least(theSpan.to, {e})");
                rest = what;
            }
        }
        let body = put_for(&format!("{also} {rest}"), "return", "goto next");
        let label = if body.contains("goto next") { " next:;" } else { "" };
        Some(format!(
            "static void {}Whole(const Span &theSpan, {}) {{\n{before}\nconst int theEnd = {end};\nfor (int {index} = (int)theSpan.from; {index} < theEnd; {index}++) {{ {{ {body} }}{label} }}\n}}\n",
            self.name, self.params
        ))
    }

    /// A sum: row by row, then over the lanes.
    fn sum(&self) -> Option<String> {
        let (mut rest, mut before, mut shared, mut own) = (self.body, String::new(), String::new(), Vec::new());
        let mut first = String::new();
        let head = loop {
            let (s, r) = statement(rest)?;
            rest = r;
            if starts(s, "for") {
                break s;
            }
            if tight(s) == ";" {
                continue;
            } else if s.contains("__shared__") {
                shared += s;
            } else if self.common(s) {
                before += s;
            } else {
                // T name[..] = value;
                if self.asks_lane(s) || cut(s, ",").is_some() || starts(s, "if") {
                    return None;
                }
                let d = s.strip_suffix(';')?;
                let (d, value) = cut(d, "=").map_or((d, None), |(d, v)| (d, Some(v)));
                let (d, dim) = d.trim().find('[').map_or((d.trim(), ""), |k| d.trim().split_at(k));
                let name = pieces(d).pop()?;
                let ty = d.strip_suffix(name)?.trim();
                let new = format!("{name}OfLane");
                before += &format!("{ty} {new}[MOST_LANES]{dim};\n");
                first += &match value {
                    Some(v) if dim.is_empty() => format!("for (int atLane = 0; atLane < allLanes; atLane++) {new}[atLane] = {v};\n"),
                    Some(v) => format!("for (int atLane = 0; atLane < allLanes; atLane++) {{ {ty} first{dim} = {v}; memcpy(&{new}[atLane], &first, sizeof first); }}\n"),
                    None => String::new(),
                };
                own.push((name.to_string(), ty.to_string(), dim.is_empty()));
            }
        };
        let from = closed(head, head.find('(')?)?;
        let (parts, body) = (&head[head.find('(')? + 1..from - 1], &head[from..]);
        let parts: Vec<&str> = parts.split(';').collect();
        let bare = |t: &str| tight(t).replace("(oflabel)", "").replace("(int)", "").replace(['(', ')'], "");
        let [start, cond, step] = parts[..] else { return None };
        let (i, at) = bare(start).strip_prefix("oflabel").or(bare(start).strip_prefix("int")).and_then(|s| s.split_once('=').map(|(a, b)| (a.to_string(), b.to_string())))?;
        let end = cond.trim().strip_prefix(i.as_str())?.trim_start().strip_prefix('<').filter(|e| !e.starts_with('='))?;
        let by = bare(step).strip_prefix(&format!("{i}+="))?.to_string();
        let all = |b: &str| b == "blockDim.x*gridDim.x" || b == "gridDim.x*blockDim.x";
        let strided = all(&by) || by == "stride" && ["blockDim.x*gridDim.x", "gridDim.x*blockDim.x"].iter().any(|b| bare(&before).contains(&format!("stride={b};")));
        let (start, step) = match at.as_str() {
            "blockIdx.x*blockDim.x+threadIdx.x" if strided => ("(long long)atBlock*allLanes", "(long long)allLanes*gridDim.x"),
            "threadIdx.x" if by == "blockDim.x" => ("0", "allLanes"),
            _ => return None,
        };
        if self.asks_lane(body) || has(body, &["return"]) || self.writes_own(body) || self.writes_own(rest) {
            return None;
        }
        let of_lane = |t: &str, x: &str| own.iter().fold(t.to_string(), |t, (n, ..)| put_for(&t, n, &format!("{n}OfLane[{x}]")));
        let last = self.over_lanes(rest, &own, &of_lane).filter(|_| shared.is_empty()).unwrap_or_else(|| {
            let rest = put_for(&of_lane(rest, "atLane"), "return", "goto next");
            let label = if rest.contains("goto next") { " next:;" } else { "" };
            format!("for (int atLane = allLanes - 1; atLane >= 0; atLane--) {{ laneNow.thread.x = atLane; laneNow.asks = laneNow.rooms = 0; {{ {shared} {rest} }}{label} }}\nif (laneNow.asks > MOST_ASKS) ofgpuCpuTooMany(\"{}\");", self.name)
        });
        Some(format!(
            "static void {}Whole(const Span &theSpan, {}) {{\n{before}\nconst int allLanes = (int)blockDim.x;\nfor (unsigned atBlock = theSpan.first; atBlock < theSpan.last; atBlock++) {{\nlaneNow.block.x = atBlock;\n{first}\
             for (long long atRow = {start}; atRow < ({end}); atRow += {step}) {{\nconst int theseLanes = least(allLanes, ({end}) - atRow);\nfor (int atLane = 0; atLane < theseLanes; atLane++) {{ const int {i} = (int)atRow + atLane; {} }}\n}}\n{last}\n}}\n}}\n",
            self.name, self.params, of_lane(body, "atLane")
        ))
    }
    /// The end of a sum by lane 0 alone, if it is `v = blockSum_(v);` for some and
    /// then `if (threadIdx.x == 0)`.
    fn over_lanes(&self, mut rest: &str, own: &[(String, String, bool)], of_lane: &dyn Fn(&str, &str) -> String) -> Option<String> {
        let mut out = String::new();
        while !rest.trim().is_empty() {
            let (s, r) = statement(rest)?;
            rest = r;
            let t = tight(s);
            if t == "__syncthreads();" {
                continue;
            } else if let Some((cond, then)) = an_if(s) {
                if tight(cond) != "threadIdx.x==0" || self.users.iter().any(|u| u != "blockIdx" && has(then, &[u])) || has(then, &["threadIdx", "return"]) {
                    return None;
                }
                out += &of_lane(then, "0");
            } else {
                let (v, _, _) = own.iter().find(|(n, ty, plain)| *plain && ty == "ofacc" && t.starts_with(&format!("{n}=")))?;
                let tree = TREES.iter().find(|(f, _)| t == format!("{v}={f}({v});"))?.1;
                out += &format!("{v}OfLane[0] = {tree}({v}OfLane, allLanes);\n");
            }
        }
        Some(out)
    }
}

/// The text of `<name>Whole`, or none.
fn whole_of(name: &str, params: &str, body: &str, users: &[String]) -> Option<String> {
    let k = Kernel { name, params, body, users };
    k.each_lane().or_else(|| k.sum())
}

/// The kernels and the `__device__` variables of a unit, from its text after the
/// preprocessor, as the rows that shim/rust.cpp includes,
/// and the text of the kernels that do their launch as loops.
fn rows_of(text: &str, twins: &[&str]) -> (String, String, String) {
    let text: String = text.lines().filter(|l| !l.trim_start().starts_with('#')).map(|l| format!("{} ", l.trim())).collect();
    // What stands outside of braces, and the braces' own text.
    let (mut items, mut depth, mut head, mut body) = (Vec::new(), 0, String::new(), String::new());
    for c in text.chars() {
        match c {
            '{' => {
                depth += 1;
                if depth > 1 {
                    body.push(c);
                }
            }
            '}' => {
                depth -= 1;
                if depth > 0 {
                    body.push(c);
                } else {
                    items.push((std::mem::take(&mut head), std::mem::take(&mut body)));
                }
            }
            ';' if depth == 0 => items.push((std::mem::take(&mut head), String::new())),
            _ if depth == 0 => head.push(c),
            _ => body.push(c),
        }
    }
    let words = |t: &str| t.split(|c| !is_word(c)).map(String::from).collect::<Vec<_>>();
    let name = |h: &str| h.split('(').next().and_then(|h| words(h).into_iter().rfind(|w| !w.is_empty())).unwrap_or_default();
    // Who waits for the other lanes, itself or by a function it calls.
    let who = |first: &[&str]| {
        let mut all: Vec<String> = first.iter().map(|w| w.to_string()).collect();
        for (h, b) in items.iter().filter(|(h, _)| h.contains('(')) {
            if words(b).iter().any(|w| all.contains(w)) {
                all.push(name(h));
            }
        }
        all
    };
    let waiting = ["__syncthreads", "__shfl_down_sync", "__shfl_xor_sync"];
    let waits = who(&waiting);
    let users = who(&[&waiting[..], &["threadIdx", "blockIdx"]].concat());
    let (mut kernels, mut globals, mut wholes) = (String::new(), String::new(), String::new());
    for (h, b) in &items {
        if h.contains("__global__") {
            let (n, tight) = (name(h), b.split_whitespace().collect::<String>());
            let mut first = tight.as_str();
            for gate in ["if(kryStop[0]!=0)return;", "if(kryStop[0]!=1)return;"] {
                first = first.strip_prefix(gate).unwrap_or(first);
            }
            let way = if ALONE.contains(&n.as_str()) {
                "ALONE"
            } else if waits.contains(&n) {
                "LAST_FIRST"
            } else if first.starts_with("if((blockIdx.x*blockDim.x+threadIdx.x)!=0)return;") {
                "ONE_LANE"
            } else {
                "EACH_LANE"
            };
            let params = h[h.find('(').unwrap() + 1..h.rfind(')').unwrap()].trim();
            if twins.contains(&n.as_str()) {
                writeln!(kernels, "    KERNEL_TWIN({n}, {way}),").unwrap();
                continue;
            }
            let whole = (way == "EACH_LANE" || way == "LAST_FIRST").then(|| whole_of(&n, params, b, &users)).flatten();
            writeln!(kernels, "    KERNEL{}({n}, {way}),", if whole.is_some() { "_WHOLE" } else { "" }).unwrap();
            wholes += &whole.unwrap_or_default();
        } else if h.contains("__device__") && !h.contains('(') && !h.contains("__constant__") {
            assert!(!h.contains('='), "a __device__ variable with a first value: {h}");
            let n = words(h.split('[').next().unwrap()).into_iter().rfind(|w| !w.is_empty()).unwrap();
            writeln!(globals, "    {{\"{n}\", &{n}, sizeof {n}}},").unwrap();
        }
    }
    assert!(!kernels.is_empty(), "a unit without kernels");
    (kernels, globals, wholes)
}
