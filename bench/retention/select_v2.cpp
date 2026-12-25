#include "select_v2.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
using Token = int32_t;
using Scores = std::vector<double>;

uint64_t pair_key(Token a, Token b) {
    return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
}

constexpr int max_postings = 128, max_ext = 32, max_anchors = 16;

struct Posting {
    int count = 0, last_page = -1, df = 0;
    std::vector<int> positions;
    void add(int pos, int page) {
        ++count;
        if (last_page != page) {
            ++df;
            last_page = page;
        }
        if (count <= max_postings) positions.push_back(pos);
    }
};

struct Definition {
    int first, last;
    std::string name;
    std::vector<int> headers; // Only header pages outside the statement.
    std::vector<std::string> refs;
};
using Definitions = std::unordered_map<std::string, std::vector<const Definition*>>;

std::string member(const std::string& name) {
    return name.substr(name.rfind(':')+1);
}

bool digit(char c) { return c >= '0' && c <= '9'; }
bool initial(char c) {
    return c == '_' || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

std::string stem(const std::string& name) {
    size_t i = name.size();
    while (i && digit(name[i-1])) --i;
    if (i < name.size()) return name.substr(0, i);
    i = name.rfind('_');
    return i == std::string::npos ? "" : name.substr(0, i+1);
}

struct Lexeme {
    std::string value;
    size_t start, end;
    bool ident() const { return initial(value.front()); }
};

// Keep byte ranges even for quoted literals so the final token of an
// assignment is included. Ignore identifiers inside strings and comments.
std::vector<Lexeme> lex(const std::string& s) {
    std::vector<Lexeme> words;
    for (size_t i = 0; i < s.size();) {
        size_t a = i;
        char c = s[i++];
        if (c == ' ' || c == '\t' || c == '\r') continue;
        if (c == '#' || (c == '/' && s[i] == '/')) {
            while (i < s.size() && s[i] != '\n') ++i;
            continue;
        }
        if (c == '/' && s[i] == '*') {
            size_t end = s.find("*/", i+1);
            i = end == std::string::npos ? s.size() : end+2;
            continue;
        }
        if (c == '"' || c == '\'') {
            while (i < s.size()) {
                char ch = s[i++];
                if (ch == c) break;
                if (ch == '\n') { --i; break; }
                if (ch == '\\' && i < s.size()) ++i;
            }
        } else if (initial(c) || digit(c)) {
            while (initial(s[i]) || digit(s[i])) ++i;
        } else if ((c == '=' || c == ':') && s[i] == c) ++i;
        words.push_back({s.substr(a, i-a), a, i});
    }
    return words;
}

bool qualifier(const std::string& s) {
    return s == "constexpr" || s == "const" || s == "static" ||
           s == "inline" || s == "extern" || s == "volatile" ||
           s == "unsigned" || s == "signed" || s == "long" || s == "short";
}

bool separator(const std::string& s) { return s == "::" || s == "."; }

// Consume a whole name so a qualified reference never yields a second,
// unqualified edge to every definition of the same member.
std::string read_name(const std::vector<Lexeme>& w, size_t& i, size_t end) {
    std::string name = w[i].value;
    while (i+2 < end && separator(w[i+1].value) && w[i+2].ident()) {
        i += 2;
        name += "::"+w[i].value;
    }
    return name;
}

void parse(const std::string& text, const std::vector<int>& pages, std::vector<Definition>& defs) {
    auto w = lex(text);
    size_t n = w.size();
    std::vector<size_t> close(n, n), stack;
    for (size_t i = 0; i < n; ++i) {
        auto& t = w[i].value;
        if (t == "(" || t == "{" || t == "[") stack.push_back(i);
        if ((t == ")" || t == "}" || t == "]") && !stack.empty()) {
            close[stack.back()] = i;
            stack.pop_back();
        }
    }
    struct Scope { size_t start, open, end; std::string prefix; };
    std::vector<Scope> scopes;
    for (size_t i = 0; i+1 < n; ++i) {
        while (!scopes.empty() && scopes.back().end <= i) scopes.pop_back();
        if (!w[i].ident()) continue;
        const auto& word = w[i].value;
        if ((word == "namespace" || word == "struct" || word == "class") && w[i+1].ident()) {
            size_t j = i+1;
            auto name = read_name(w,j,n);
            ++j;
            while (j < n && w[j].value == "\n") ++j;
            if (j < n && w[j].value == "{" && close[j] < n) {
                if (!scopes.empty()) name = scopes.back().prefix+name;
                scopes.push_back({i,j,close[j],name+"::"});
                i = j;
                continue;
            }
        }
        if (w[i+1].value != "=" && w[i+1].value != "(") continue;
        size_t a = i, rhs = i+2, end = rhs;
        bool python = i && w[i-1].value == "def";
        // Include the type and its qualifiers even across line breaks.
        auto previous = [&](size_t pos) {
            while (pos && w[pos-1].value == "\n") --pos;
            return pos;
        };
        while (a >= 2 && separator(w[a-1].value) && w[a-2].ident()) a -= 2;
        size_t name_start = a;
        size_t before = previous(a);
        if (before && w[before-1].ident()) {
            const auto& type = w[before-1].value;
            if (before == a || qualifier(type) || type == "int" || type == "bool" ||
                type == "auto" || type == "float" || type == "double" || type == "void")
                a = before-1;
        }
        while (a) {
            size_t pos = previous(a);
            if (!pos || !qualifier(w[pos-1].value)) break;
            a = pos-1;
        }
        if (w[i+1].value == "=") {
            while (end < n && w[end].value != ";") {
                if (w[end].value == "\n" && end > rhs) {
                    const auto& prev = w[end-1].value;
                    if (prev != "+" && prev != "-" && prev != "*" && prev != "/" &&
                        prev != "?" && prev != ":" && prev != "\n" &&
                        (end+1 == n || w[end+1].value != ";")) break;
                }
                end = close[end] < n ? close[end]+1 : end+1;
            }
            if (end < n && w[end].value == ";") ++end;
            if (end == rhs) continue;
        } else if (w[i+1].value == "(" && a < i && close[i+1] < n) {
            rhs = close[i+1]+1;
            while (rhs < n && w[rhs].value == "\n") ++rhs;
            if (rhs == n) continue;
            if (python && w[rhs].value == ":") {
                end = ++rhs;
                while (end < n) {
                    if (w[end].value == "\n" && end+1 < n &&
                        w[end+1].start == w[end].end && w[end+1].value != "\n") break;
                    ++end;
                }
                while (end > rhs && w[end-1].value == "\n") --end;
            } else if (w[rhs].value == "{" && close[rhs] < n) {
                end = close[rhs]+1;
            } else continue;
        } else continue;
        auto name = read_name(w,name_start,i+1);
        if (!scopes.empty()) name = scopes.back().prefix+name;
        // Include closing braces immediately following the statement, but
        // never pull in unrelated statements between a header and its member.
        size_t next = end;
        for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
            while (next < n && w[next].value == "\n") ++next;
            if (next != it->end || next-it->open > 32) break;
            end = ++next;
            if (next < n && w[next].value == ";") ++next;
        }
        Definition d{pages[w[a].start], pages[w[end-1].end-1], std::move(name), {}, {}};
        for (const auto& scope : scopes)
            for (int p = pages[w[scope.start].start]; p <= pages[w[scope.open].start] && p < d.first; ++p)
                if (d.headers.empty() || d.headers.back() != p) d.headers.push_back(p);
        for (size_t j = rhs; j < end; ++j)
            if (w[j].ident()) d.refs.push_back(read_name(w,j,end));
        defs.push_back(std::move(d));
    }
}

struct State {
    int len = 0, link = -1;
    std::unordered_map<Token,int> next;
};

// Each state represents an end-position equivalence class of question substrings.
void longest(const std::vector<Token>& ids, int page, const Token* q, int m, Scores& score) {
    std::vector<State> st(1);
    st.reserve(2*size_t(m)+1);
    int last = 0;
    for (int i = 0; i < m; ++i) {
        int p = last, cur = int(st.size());
        st.push_back({st[p].len+1, 0, {}});
        last = cur;
        while (p >= 0 && st[p].next.emplace(q[i], cur).second) p = st[p].link;
        if (p < 0) continue;
        int v = st[p].next.at(q[i]);
        if (st[v].len == st[p].len+1) {
            st[cur].link = v;
            continue;
        }
        int clone = int(st.size());
        st.push_back(st[v]);
        st[clone].len = st[p].len+1;
        st[cur].link = st[v].link = clone;
        while (p >= 0 && st[p].next.at(q[i]) == v) {
            st[p].next[q[i]] = clone;
            p = st[p].link;
        }
    }
    int p = 0, len = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        auto it = st[p].next.find(ids[i]);
        while (p && it == st[p].next.end()) {
            p = st[p].link;
            len = st[p].len;
            it = st[p].next.find(ids[i]);
        }
        if (it != st[p].next.end()) {
            p = it->second;
            ++len;
        } else len = 0;
        score[i/page] = std::max(score[i/page], double(len));
    }
}
} // namespace

struct RetainIndex {
    int page, count;
    std::vector<Token> ids;
    std::unordered_map<Token,Posting> singles;
    std::unordered_map<uint64_t,Posting> pairs;
    Scores rare;
    std::vector<std::string> vocab;
    std::vector<Definition> definitions;
    Definitions defs;
    std::unordered_map<std::string, std::vector<std::string>> families;

    std::string decode(const Token* seq, int n, std::vector<int>* offsets = nullptr) const {
        std::string text;
        for (int i = 0; i < n; ++i) {
            if (size_t(seq[i]) < vocab.size()) text += vocab[seq[i]];
            else text += ' ';
            if (offsets) offsets->resize(text.size(), i);
        }
        return text;
    }
};

RetainIndex* retain_index_create(const Token* ids, int n, int page,
                                 const char* const* pieces, int size) try {
    if (!ids || n <= 0 || page < 8 || page > 512 || (page & (page-1)) || size < 0)
        return nullptr;
    auto x = std::make_unique<RetainIndex>();
    x->page = page;
    x->count = 1+(n-1)/page;
    x->ids.assign(ids, ids+n);
    for (int i = 0; i < n; ++i) {
        x->singles[ids[i]].add(i, i/page);
        if (i) x->pairs[pair_key(ids[i-1], ids[i])].add(i, i/page);
    }
    x->rare.resize(x->count);
    for (int i = 1; i < n; ++i)
        x->rare[i/page] += 1.0 / x->pairs.at(pair_key(ids[i-1],ids[i])).count;
    if (pieces && size) {
        for (int i = 0; i < size; ++i) x->vocab.emplace_back(pieces[i] ? pieces[i] : " ");
        std::vector<int> offsets;
        auto text = x->decode(ids,n,&offsets);
        for (auto& pos : offsets) pos /= page;
        parse(text, offsets, x->definitions);
        // Storage is final before indexing the same definition under both keys.
        for (auto& d : x->definitions) {
            x->defs[d.name].push_back(&d);
            if (d.name.find(':') != std::string::npos) x->defs[member(d.name)].push_back(&d);
        }
        // Resolve local and enclosing names after indexing forward declarations.
        for (auto& d : x->definitions) {
            auto prefix = d.name.substr(0,d.name.rfind(':')+1);
            for (auto& ref : d.refs) {
                for (size_t len = prefix.size(); len; ) {
                    auto local = prefix.substr(0,len)+ref;
                    if (x->defs.count(local)) { ref = std::move(local); break; }
                    len = prefix.rfind(':',len-3)+1;
                }
            }
        }
        for (const auto& entry : x->defs) {
            if (entry.first.find(':') != std::string::npos) continue;
            auto key = stem(entry.first);
            if (!key.empty()) x->families[key].push_back(entry.first);
        }
    }
    return x.release();
} catch (...) { return nullptr; }

void retain_index_destroy(RetainIndex* idx) { delete idx; }

#ifdef RETAIN_TEST_SCORES
void retain_test_scores(const RetainIndex* x, const Token* q, int m, double* out) {
    Scores scores(x->count);
    longest(x->ids,x->page,q,m,scores);
    std::copy(scores.begin(),scores.end(),out);
}
#endif

namespace {
void idf(const RetainIndex& x, const Token* q, int m, Scores& score) {
    struct Anchor { const Posting* list; int at, width; };
    std::vector<Anchor> anchors;
    for (int i = 0; i < m; ++i) {
        auto s = x.singles.find(q[i]);
        if (s != x.singles.end()) anchors.push_back({&s->second,i,1});
        if (!i) continue;
        auto b = x.pairs.find(pair_key(q[i-1],q[i]));
        if (b != x.pairs.end()) anchors.push_back({&b->second,i,2});
    }
    auto limit = anchors.begin()+std::min<size_t>(max_anchors,anchors.size());
    std::partial_sort(anchors.begin(),limit,anchors.end(),[](Anchor a, Anchor b) {
        if (a.list->df != b.list->df) return a.list->df < b.list->df;
        if (a.width != b.width) return a.width > b.width;
        return a.at < b.at;
    });
    for (auto it = anchors.begin(); it != limit; ++it) {
        auto a = *it;
        double weight = std::log((x.count+1.0)/(a.list->df+1.0));
        if (!weight) continue;
        for (int pos : a.list->positions) {
            int left = a.width-1, right = 0;
            while (left < a.width-1+max_ext && left < pos && left < a.at &&
                   x.ids[pos-left-1] == q[a.at-left-1]) ++left;
            while (right < max_ext && right < int(x.ids.size())-pos-1 && right < m-a.at-1 &&
                   x.ids[pos+right+1] == q[a.at+right+1]) ++right;
            for (int j = (pos-left)/x.page; j <= (pos+right)/x.page; ++j)
                score[j] = std::max(score[j],weight*(1+left+right));
        }
    }
}

struct Selection {
    int free;
    std::vector<bool> kept, conflict;
    Selection(int k, int count) : free(k), kept(count), conflict(count) {}
    void take(int p) {
        if (free && size_t(p) < kept.size() && !kept[p]) {
            kept[p] = true;
            --free;
        }
    }
};

bool resolve(const RetainIndex& x, const Token* q, int m, bool graph,
             Selection& sel, Scores& score, RetainStats& stats) {
    std::vector<std::pair<const Definition*,int>> queue;
    queue.reserve(8);
    auto selected = [&](const Definition* d) {
        return std::any_of(queue.begin(),queue.end(),[&](auto item) { return item.first == d; });
    };
    auto enqueue = [&](const std::string& name, int depth) {
        auto it = x.defs.find(name);
        if (it == x.defs.end()) return true;
        if (it->second.size() != 1) return false;
        auto d = it->second.front();
        if (queue.size() < 8 && !selected(d)) queue.emplace_back(d,depth);
        return true;
    };
    // Keep quoted names, contractions and comment punctuation searchable.
    auto question = x.decode(q,m);
    for (size_t i = 0; i < question.size() && queue.size() < 8;) {
        size_t start = i++;
        if (!initial(question[start]) && !digit(question[start])) continue;
        while (initial(question[i]) || digit(question[i])) ++i;
        if (!initial(question[start])) continue;
        auto name = question.substr(start,i-start);
        while (i < question.size()) {
            size_t width = question[i] == '.' ? 1 : question.compare(i,2,"::") == 0 ? 2 : 0;
            if (!width || !initial(question[i+width])) break;
            i += width;
            start = i;
            while (initial(question[i]) || digit(question[i])) ++i;
            name += "::"+question.substr(start,i-start);
        }
        // Ambiguous roots leave IDF's ranking and mandatory pages untouched.
        if (!enqueue(name,0)) return false;
    }
    if (queue.empty()) return false;
    for (size_t i = 0; graph && i < queue.size(); ++i) {
        auto item = queue[i];
        if (item.second < 3)
            for (auto& ref : item.first->refs) enqueue(ref,item.second+1);
    }
    stats.hops_used = queue.back().second;
    stats.symbols_resolved = uint32_t(queue.size());
    auto visit = [](const Definition* d, auto fn) {
        for (int p : d->headers) fn(p);
        for (int p = d->first; p <= d->last; ++p) fn(p);
    };
    std::unordered_set<std::string> checked;
    auto penalize = [&](const std::string& name) {
        for (auto d : x.defs.at(name)) {
            if (selected(d)) continue;
            ++stats.decoys_penalized;
            visit(d,[&](int p) {
                score[p] -= 32;
                sel.conflict[p] = true;
            });
        }
    };
    for (auto item : queue) {
        auto bare = member(item.first->name);
        auto key = stem(bare);
        auto family = x.families.find(key);
        if (family == x.families.end()) {
            if (checked.insert(bare).second) penalize(bare);
        } else if (checked.insert(key).second) {
            for (auto& name : family->second) penalize(name);
        }
    }
    // Charge only new pages. Never spend the last slot on half a statement.
    for (auto item : queue) {
        int cost = 0;
        visit(item.first,[&](int p) { cost += !sel.kept[p]; });
        bool fits = cost <= sel.free;
        visit(item.first,[&](int p) {
            score[p] += 32;
            if (fits) sel.take(p);
            else sel.conflict[p] = true;
        });
    }
    return true;
}

void rank_pages(const RetainIndex& x, int mode, int m, const Scores& score, Selection& sel) {
    auto neighborhood = [&](int p) {
        for (int j : {p,p+1,p-1,p+2})
            if (size_t(j) < sel.kept.size() && !sel.conflict[j]) sel.take(j);
    };
    if (mode == RETAIN_MODE_LONGEST) {
        // Bucket by integer match length, with descending page ID for ties.
        std::vector<int> head(size_t(m)+1,-1), next(x.count);
        for (int p = 0; p < x.count; ++p) if (!sel.kept[p]) {
            int& first = head[int(score[p])];
            next[p] = first;
            first = p;
        }
        for (int len = m; len >= 0 && sel.free; --len)
            for (int p = head[len]; p >= 0 && sel.free; p = next[p]) neighborhood(p);
        return;
    }
    std::vector<int> order;
    for (int p = 0; p < x.count; ++p)
        if (!sel.conflict[p] && (!sel.kept[p] || mode >= RETAIN_MODE_SYMBOL) &&
            (mode < RETAIN_MODE_IDF || score[p] > 0)) order.push_back(p);
    auto better = [&](int a, int b) {
        return score[a] == score[b] ? a > b : score[a] > score[b];
    };
    std::sort(order.begin(),order.end(),better);
    for (int p : order) {
        if (!sel.free) break;
        neighborhood(p);
    }
}
} // namespace

int retain_select_pages(const RetainIndex* idx, const Token* q, int m,
                        int budget, int mode, uint32_t* out, int capacity,
                        RetainStats* stats) try {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    if (stats) *stats = {};
    if (!idx || m < 0 || (m && !q) || budget < 0 || mode < 0 || mode > 7 ||
        capacity < 0) return -1;
    const auto& x = *idx;
    int k = budget >= int(x.ids.size()) ? x.count : budget/x.page;
    if (capacity < k || (k && !out)) return -1;
    RetainStats result{};
    int sink = k >= 3 ? std::min((32+x.page-1)/x.page,k-2) : int(k == 2);
    int tail = k >= 3 ? std::min(k-sink-1,std::max(1,k/4)) : k-sink;
    result.mandatory_pages = sink+tail;
    Selection sel(k,x.count);
    for (int i = 0; i < sink; ++i) sel.take(i);
    for (int i = 0; i < tail; ++i) sel.take(x.count-1-i);
    // Legacy 16-token selectors used a two-page minimum tail for K >= 4.
    if (mode <= RETAIN_MODE_LONGEST && x.page == 16 && k >= 4 && tail == 1)
        sel.take(x.count-2);
    if (sel.free && k < x.count && mode != RETAIN_MODE_RECENT) {
        if (mode >= RETAIN_MODE_SYMBOL && x.vocab.empty()) mode = RETAIN_MODE_IDF;
        Scores score(x.count);
        if (mode == RETAIN_MODE_RARE) score = x.rare;
        else if (mode == RETAIN_MODE_QUERY) {
            std::unordered_set<uint64_t> pairs;
            for (int i = 1; i < m; ++i) pairs.insert(pair_key(q[i-1],q[i]));
            for (size_t i = 1; i < x.ids.size(); ++i)
                score[i/x.page] += pairs.count(pair_key(x.ids[i-1],x.ids[i]));
        } else if (mode == RETAIN_MODE_LONGEST) longest(x.ids,x.page,q,m,score);
        else {
            if (mode != RETAIN_MODE_CLEAN_GRAPH) idf(x,q,m,score);
            if (mode >= RETAIN_MODE_SYMBOL &&
                !resolve(x,q,m,mode >= RETAIN_MODE_GRAPH,sel,score,result)) {
                if (mode == RETAIN_MODE_CLEAN_GRAPH) idf(x,q,m,score);
                mode = RETAIN_MODE_IDF;
            }
        }
        if (sel.free && mode != RETAIN_MODE_CLEAN_GRAPH) rank_pages(x,mode,m,score,sel);
    }
    for (int p = x.count-1; p >= 0 && sel.free; --p)
        if (!sel.conflict[p]) sel.take(p);
    for (int p = 0; p < x.count; ++p)
        if (sel.kept[p]) out[result.pages_selected++] = uint32_t(p);
    result.select_ms = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    if (stats) *stats = result;
    return int(result.pages_selected);
} catch (...) { return -1; }
