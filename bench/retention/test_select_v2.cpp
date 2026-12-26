// Build with -DRETAIN_TEST_SCORES for direct score comparisons as well as page parity.
#include "select_v2.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

using Tokens = std::vector<int32_t>;
using Pages = std::vector<uint32_t>;
using Index = std::unique_ptr<RetainIndex,decltype(&retain_index_destroy)>;
extern "C" int select_kv(const int32_t*,int,const int32_t*,int,int,int,int32_t*);
#ifdef RETAIN_TEST_SCORES
void retain_test_scores(const RetainIndex*,const int32_t*,int,double*);
#endif

Index build(const Tokens& ids, int page, const std::vector<std::string>& vocab = {}) {
    std::vector<const char*> pieces;
    for (auto& s : vocab) pieces.push_back(s.c_str());
    Index idx(retain_index_create(ids.data(),ids.size(),page,pieces.data(),pieces.size()),
              retain_index_destroy);
    assert(idx);
    return idx;
}

Pages run(const Index& idx, const Tokens& q, int budget, int mode, RetainStats* stats = nullptr) {
    Pages pages(budget/8+1);
    RetainStats s{};
    int n = retain_select_pages(idx.get(),q.data(),q.size(),budget,mode,pages.data(),pages.size(),&s);
    assert(n >= 0 && uint32_t(n) == s.pages_selected && s.select_ms >= 0);
    pages.resize(n);
    assert(std::is_sorted(pages.begin(),pages.end()));
    assert(std::adjacent_find(pages.begin(),pages.end()) == pages.end());
    if (stats) *stats = s;
    return pages;
}

void parity() {
    std::mt19937 rng(927);
    for (int trial = 0; trial < 1000; ++trial) {
        int n = 65+rng()%1500, m = trial%101, alphabet = 1+rng()%36;
        Tokens ids(n), q(m);
        for (auto& id : ids) id = int(rng()%alphabet)-4;
        for (auto& id : q) id = int(rng()%alphabet)-4;
        if (trial%3 == 0 && m <= n) std::copy(q.begin(),q.end(),ids.begin()+(n-m)/2);
        auto idx = build(ids,16);
#ifdef RETAIN_TEST_SCORES
        std::vector<double> expected((n+15)/16), actual(expected.size());
        std::vector<int> lengths(m+1);
        for (int i = 0; i < n; ++i)
            for (int j = m; j > 0; --j) {
                lengths[j] = ids[i] == q[j-1] ? lengths[j-1]+1 : 0;
                expected[i/16] = std::max(expected[i/16],double(lengths[j]));
            }
        retain_test_scores(idx.get(),q.data(),m,actual.data());
        assert(actual == expected);
#endif
        for (int k : {4,5,6,7,8,16,32,int(4+rng()%80)}) {
            for (int mode = 0; mode <= 3; ++mode) {
                Tokens out(n);
                int len = select_kv(ids.data(),n,q.data(),m,k*16,mode,out.data());
                assert(len > 0);
                Pages legacy;
                for (int i = 0; i < len; i += 16) legacy.push_back(out[i]/16);
                assert(run(idx,q,k*16,mode) == legacy);
            }
        }
    }
    std::puts("Legacy page parity passed (8000 cases per mode)");
#ifdef RETAIN_TEST_SCORES
    std::puts("Longest score parity passed (1000 contexts)");
#endif
}

void geometry() {
    for (int p : {8,16,32,64,128,256,512}) {
        Tokens ids(40*p+3,9);
        ids[12*p-1] = 42;
        ids[12*p] = 43;
        auto idx = build(ids,p);
        for (int k = 0; k <= 41; ++k) {
            int budget = k == 41 ? int(ids.size()) : k*p+1;
            Pages idf;
            for (int mode = 0; mode < 8; ++mode) {
                RetainStats stats;
                auto pages = run(idx,{42,43},budget,mode,&stats);
                assert(int(pages.size()) == k && (!k || pages.back() == 40));
                if (k >= 3) {
                    int sink = std::min((32+p-1)/p,k-2);
                    int tail = std::min(k-sink-1,std::max(1,k/4));
                    assert(stats.mandatory_pages == uint32_t(sink+tail));
                    for (int j = 0; j < sink; ++j) assert(pages[j] == uint32_t(j));
                    assert(pages[k-tail] == uint32_t(41-tail));
                }
                if (mode == 4) {
                    idf = pages;
                    if (k >= 10) for (int j : {11,12})
                        assert(std::binary_search(pages.begin(),pages.end(),j));
                }
                if (mode > 4) assert(pages == idf);
            }
        }
    }
    // Both individual tokens occur on every page. Only the pair has IDF.
    Tokens repeated(64*16,0);
    for (int i = 0; i < 64; ++i) {
        repeated[i*16] = 1;
        repeated[i*16+3] = 2;
    }
    repeated[9*16+1] = 2;
    assert(run(build(repeated,16),{1,2},64,4) == Pages({0,1,9,63}));
    // Document frequency outranks raw frequency even beyond the posting cap.
    Tokens dense(16*256,0);
    std::fill_n(dense.begin()+3*256,200,1);
    dense[6*256] = dense[7*256] = 2;
    assert(run(build(dense,256),{1,2},3*256,4) == Pages({0,3,15}));
    Tokens ids(128);
    for (int p : {0,4,17,1024})
        assert(!retain_index_create(ids.data(),128,p,nullptr,0));
    auto idx = build(ids,16);
    uint32_t out[4] = {99};
    assert(retain_select_pages(idx.get(),nullptr,1,64,0,out,4,nullptr) < 0);
    assert(retain_select_pages(idx.get(),nullptr,0,64,8,out,4,nullptr) < 0);
    assert(retain_select_pages(idx.get(),nullptr,0,64,0,out,3,nullptr) < 0 && out[0] == 99);
    assert(retain_select_pages(idx.get(),nullptr,0,64,0,nullptr,4,nullptr) < 0);
}

Tokens bytes(const std::string& s) { return Tokens(s.begin(),s.end()); }

void symbols() {
    std::vector<std::string> vocab;
    for (int i = 0; i < 128; ++i) vocab.emplace_back(1,char(i));
    for (int p : {16,128,256}) {
        std::string s(64*p,' ');
        std::string target = "static constexpr int ledger_quota_76163 = 128;";
        int start = p*10-2;
        s.replace(start,target.size(),target);
        s.replace(48*p,0,"\nconst int ledger_quota_76164 = 999;\n");
        s.resize(64*p);
        auto idx = build(bytes(s),p,vocab);
        for (int mode : {5,6,7}) {
            RetainStats stats;
            auto pages = run(idx,bytes("What is ledger_quota_76163?"),16*p,mode,&stats);
            assert(stats.decoys_penalized == 1 && stats.symbols_resolved == 1);
            for (int j = start/p; j <= (start+int(target.size())-1)/p; ++j)
                assert(std::binary_search(pages.begin(),pages.end(),j));
            assert(!std::binary_search(pages.begin(),pages.end(),48));
        }
    }
    // Multi-byte pieces, split identifiers and statements ending exactly at a boundary.
    vocab = {"\n","constexpr int ","ledger_quota_","76163"," = 128;","76164",
             "region_cap_ivy"," = ","config_limit_orchid",";","middle","bridge",
             "region_cap_oak","bool check(int x) { return "," > x; }","def check(x):\n    return ",
             "check"," = 128\n","// ledger_quota_76163 = 777;\n"};
    Tokens ids(16*40);
    auto put = [&](int at, Tokens seq) { std::copy(seq.begin(),seq.end(),ids.begin()+at); };
    put(8*16-2,{1,2,3,4});
    put(29*16,{1,2,5,4});
    put(12*16,{18});
    auto idx = build(ids,16,vocab);
    assert(run(idx,{2,3},80,7) == Pages({0,1,7,8,39}));
    assert(run(idx,{2,3},64,7) == Pages({0,1,38,39}));
    // With enough room to reach a competing definition, skip it and keep
    // the next most recent clean page.
    auto clean = run(idx,{2,3},16*36,7);
    assert(clean.size() == 36 && !std::binary_search(clean.begin(),clean.end(),29));
    put(8*16-2,{0,0,0,0});
    put(8*16-4,{1,2,3,4});
    assert(run(build(ids,16,vocab),{2,3},64,7) == Pages({0,1,7,39}));
    ids.assign(ids.size(),0);
    put(16*4,{6,7,8,9});
    put(16*10,{8,17});
    put(16*33,{12,4});
    RetainStats stats;
    idx = build(ids,16,vocab);
    assert(run(idx,{6},80,7,&stats) == Pages({0,1,4,10,39}));
    assert(stats.hops_used == 1 && stats.symbols_resolved == 2 && stats.decoys_penalized == 1);
    run(idx,{6},80,5,&stats);
    assert(stats.symbols_resolved == 1 && !stats.hops_used);
    put(16*4,{6,7,10,9});
    put(16*7,{10,7,8,9});
    for (int mode : {6,7}) {
        assert(run(build(ids,16,vocab),{6},96,mode,&stats) == Pages({0,1,4,7,10,39}));
        assert(stats.hops_used == 2 && stats.symbols_resolved == 3);
    }
    put(16*7,{10,7,11,9});
    put(16*14,{11,7,8,9});
    assert(run(build(ids,16,vocab),{6},112,7,&stats) == Pages({0,1,4,7,10,14,39}));
    assert(stats.hops_used == 3 && stats.symbols_resolved == 4);
    put(16*10,{8,7,12,9});
    run(build(ids,16,vocab),{6},256,7,&stats);
    assert(stats.hops_used == 3 && stats.symbols_resolved == 4);
    put(16*7,{10,7,6,9});
    run(build(ids,16,vocab),{6},256,6,&stats);
    assert(stats.hops_used == 1 && stats.symbols_resolved == 2);
    for (Tokens body : {Tokens{13,8,14},Tokens{15,8}}) {
        ids.assign(ids.size(),0);
        put(16*6-1,body);
        put(16*10,{8,17});
        assert(run(build(ids,16,vocab),{16},96,7,&stats) == Pages({0,1,5,6,10,39}));
    }
    vocab = {"\n","static\nconstexpr int\n","ledger_quota_76163 =\n",
             "100 +\n","28;","What's the value of 'ledger_quota_76163'?"};
    ids.assign(ids.size(),0);
    put(16*9-1,{1,2,3,4});
    assert(run(build(ids,16,vocab),{5},80,7) == Pages({0,1,8,9,39}));
    std::string many = "root = ";
    for (char c = 'a'; c <= 'j'; ++c) many += std::string(1,c)+" + ";
    many += "0;\n";
    for (char c = 'a'; c <= 'j'; ++c) many += std::string(1,c)+" = 1;\n";
    vocab.clear();
    for (int i = 0; i < 128; ++i) vocab.emplace_back(1,char(i));
    many.resize(1024,' ');
    run(build(bytes(many),16,vocab),bytes("root"),512,7,&stats);
    assert(stats.symbols_resolved == 8);
}

void scopes() {
    // Match studio_gen's 32-token stride and split ledger_quota at token 16.
    std::vector<std::string> vocab{"\n","namespace"," {"," constexpr"," int"," led","ger",
        "_quota"," = ","259",";"," }","::","What is the numeric value of ",
        "? Answer only with digits.","ledger_quota",".","999"," reg","ion","0","region0"};
    Tokens ids(16*112);
    auto plant = [&](int pos, int region) {
        int suffix = int(vocab.size());
        vocab.push_back(std::to_string(1000+region).substr(1));
        Tokens block{1,18,19,20,suffix,2,3,4,5,6,7,8,region == 73 ? 9 : 17,10,11};
        std::copy(block.begin(),block.end(),ids.begin()+pos);
        return suffix;
    };
    int target = 0;
    for (int i = 0; i <= 50; ++i) {
        int suffix = plant(22+32*i,33+i);
        if (i == 40) target = suffix;
    }
    auto idx = build(ids,16,vocab);
    RetainStats stats;
    for (int mode : {5,6,7}) {
        for (int sep : {12,16}) {
            auto pages = run(idx,{13,21,target,sep,15,14},512,mode,&stats);
            for (int p : {81,82}) assert(std::binary_search(pages.begin(),pages.end(),p));
            assert(stats.symbols_resolved == 1 && stats.decoys_penalized == 50);
            for (auto p : pages) assert(p < 2 || p == 81 || p == 82 || p > 102);
        }
    }

    // In a densely planted prefix every nonmandatory page can conflict.
    // Check all six depths even when the clean selection underfills its budget.
    ids.assign(16384,0);
    int base = int(vocab.size());
    int slots = 0;
    for (int pos = 22; pos < int(ids.size())-24; pos += 32, ++slots)
        plant(pos,slots);
    idx = build(ids,16,vocab);
    for (int i = 1; i <= 6; ++i) {
        int slot = slots*i/7;
        for (int mode : {5,6,7}) {
            auto pages = run(idx,{13,21,base+slot,12,15,14},512,mode,&stats);
            assert(stats.decoys_penalized == uint32_t(slots-1));
            for (int p : {2*slot+1,2*slot+2})
                assert(std::binary_search(pages.begin(),pages.end(),p));
        }
    }

    vocab.clear();
    for (int i = 0; i < 128; ++i) vocab.emplace_back(1,char(i));
    std::string text(64*64,' ');
    auto put = [&](int at, std::string line) { text.replace(at,line.size(),line); };
    put(4*64,"namespace wrong { int b = 2; int c = 3; }");
    put(8*64,"ns1::a = ns2::b;");
    put(12*64,"namespace ns2 { int b = c; }");
    put(16*64,"namespace ns2 { int c = 259; }");
    put(20*64,"struct Outer { class Inner\n{ public: static int b = 5; }; };");
    put(22*64,"int after = 3;");
    put(24*64,"// namespace ns2 { int b = 9; }\n");
    put(26*64,"namespace large {\n");
    put(34*64,"int other = 0;\n");
    put(40*64,"constexpr int member = 7;\n}");
    put(44*64,"namespace region0073 { constexpr int ledger_quota = 259; }");
    // Both the opening header and the closing brace fall outside the assignment page.
    put(52*64-17,"namespace edge { constexpr int value = 1;");
    put(53*64,"}");
    put(48*64,"namespace region0001 { constexpr int ledger_quota = 123; }");
    idx = build(bytes(text),64,vocab);
    for (int mode : {6,7}) {
        assert(run(idx,bytes("ns1::a"),5*64,mode,&stats) == Pages({0,8,12,16,63}));
        assert(stats.symbols_resolved == 3 && stats.hops_used == 2);
    }
    for (int mode : {5,6,7}) {
        assert(run(idx,bytes("edge::value"),320,mode) == Pages({0,51,52,53,63}));
        assert(run(idx,bytes("Outer::Inner::b"),192,mode) == Pages({0,20,63}));
        assert(run(idx,bytes("ns2::c and after"),256,mode) == Pages({0,16,22,63}));
        assert(run(idx,bytes("after"),192,mode) == Pages({0,22,63}));
        assert(run(idx,bytes("large.member"),256,mode) == Pages({0,26,40,63}));
        assert(run(idx,bytes("region0073::ledger_quota"),192,mode) == Pages({0,44,63}));
        assert(run(idx,bytes("ns2::b and Outer.Inner.b"),256,mode) == Pages({0,12,20,63}));
        for (auto query : {"ledger_quota", "region0073", "missing::ledger_quota"}) {
            Tokens q = bytes(query);
            assert(run(idx,q,256,mode,&stats) == run(idx,q,256,4));
            assert(stats.symbols_resolved == 0);
        }
    }
    std::puts("Qualified scope, conflict, alias and IDF fallback tests passed");
}

void benchmark() {
    std::mt19937 rng(53);
    std::puts("Warm median us, P=16 budget=512 m=32, 101 trials");
    std::puts("tokens  recent    rare   query longest     idf  symbol   graph   clean");
    for (int n : {16384,32768,65536,131072}) {
        Tokens ids(n);
        std::vector<std::string> vocab = {"\n","region_cap_ivy"," = ","config_limit_orchid",
                                          ";\n"," = 128;\n","region_cap_oak"};
        for (int i = 0; i < 4096; ++i) vocab.push_back(" t"+std::to_string(i)+" ");
        for (auto& id : ids) id = 7+rng()%4096;
        for (int i = 64; i < n; i += 512) {
            ids[i] = 0; ids[i+1] = 6; ids[i+2] = 5;
        }
        Tokens alias{0,1,2,3,4};
        std::copy(alias.begin(),alias.end(),ids.begin()+n/3);
        ids[n/2] = 0; ids[n/2+1] = 3; ids[n/2+2] = 5;
        auto idx = build(ids,16,vocab);
        Tokens q(ids.begin()+100,ids.begin()+132);
        q[16] = 1;
        std::printf("%6d",n);
        for (int mode = 0; mode < 8; ++mode) {
            std::vector<double> samples;
            uint32_t out[32];
            for (int i = -5; i < 101; ++i) {
                auto start = std::chrono::steady_clock::now();
                int count = retain_select_pages(idx.get(),q.data(),32,512,mode,out,32,nullptr);
                auto end = std::chrono::steady_clock::now();
                assert(count == 32);
                if (i >= 0) samples.push_back(std::chrono::duration<double,std::micro>(end-start).count());
            }
            std::sort(samples.begin(),samples.end());
            std::printf("%8.1f",samples[50]);
        }
        std::puts("");
    }
}

int main() {
    geometry();
    parity();
    symbols();
    scopes();
    std::puts("All tests passed");
    benchmark();
}
