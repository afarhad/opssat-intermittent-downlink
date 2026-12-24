#pragma once

// Receiver-side 110-feature construction from delivered telemetry samples.
// No labels, segment identities, hidden source history or simulator state.
#include "receiver_history.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace opssat_online {
constexpr std::array<const char*,9> kChannels={
    "CADC0872","CADC0873","CADC0874","CADC0884","CADC0886",
    "CADC0888","CADC0890","CADC0892","CADC0894"};
struct Calibration { double median=0,scale=1,cadence=1; };
inline std::array<Calibration,9> load_calibration(const std::string& path) {
    std::ifstream file(path);if(!file)throw std::runtime_error("channel calibration missing");
    std::array<Calibration,9> result{};std::string line;std::getline(file,line);
    for(unsigned i=0;i<9;++i){
        if(!std::getline(file,line))throw std::runtime_error("short channel calibration");
        std::stringstream s(line);std::string name,m,scale,cad;
        if(!std::getline(s,name,',')||!std::getline(s,m,',')||
           !std::getline(s,scale,',')||!std::getline(s,cad,','))
            throw std::runtime_error("bad channel calibration");
        if(name!=kChannels[i])throw std::runtime_error("channel calibration order mismatch");
        result[i]={std::stod(m),std::stod(scale),std::stod(cad)};
    }
    if(std::getline(file,line))throw std::runtime_error("extra channel calibration rows");
    return result;
}
inline double mean(const std::vector<double>& x) {
    return x.empty()?0:std::accumulate(x.begin(),x.end(),0.0)/x.size();
}
inline double variance(const std::vector<double>& x) {
    if(x.empty())return 0;
    const double m=mean(x);double sum=0;
    for(double v:x)sum+=(v-m)*(v-m);
    return sum/x.size();
}
inline double quantile(const std::vector<double>& x,double q) {
    if(x.empty())return 0;
    std::vector<double> y=x;std::sort(y.begin(),y.end());
    double at=q*(y.size()-1);auto lo=static_cast<std::size_t>(std::floor(at));
    auto hi=static_cast<std::size_t>(std::ceil(at));
    return y[lo]+(y[hi]-y[lo])*(at-lo);
}
inline std::vector<double> diff(const std::vector<double>& x) {
    std::vector<double> d;if(x.size()<2)return d;d.reserve(x.size()-1);
    for(std::size_t i=1;i<x.size();++i)d.push_back(x[i]-x[i-1]);
    return d;
}
inline double ptp(const std::vector<double>& x) {
    if(x.empty())return 0;
    auto [lo,hi]=std::minmax_element(x.begin(),x.end());return *hi-*lo;
}
inline std::vector<double> smooth_same(const std::vector<double>& x,unsigned width) {
    const std::size_t n=x.size(),outsize=std::max<std::size_t>(n,width);
    const std::size_t start=(std::min<std::size_t>(n,width)-1)/2;
    std::vector<double> out(outsize,0);
    for(std::size_t out_i=0;out_i<outsize;++out_i){
        std::size_t full_i=out_i+start;
        for(std::size_t j=0;j<width;++j)
            if(full_i>=j && full_i-j<n)out[out_i]+=x[full_i-j]/width;
    }
    return out;
}
inline unsigned peak_count(const std::vector<double>& x) {
    if(x.size()<3)return 0;
    double required=.1*ptp(x);unsigned count=0;
    for(std::size_t i=1;i+1<x.size();++i){
        if(!(x[i]>x[i-1]))continue;
        std::size_t end=i;
        while(end+1<x.size() && x[end+1]==x[i])++end;
        if(end+1==x.size() || !(x[end+1]<x[i])){i=end;continue;}
        double leftmin=x[i],rightmin=x[i];
        for(std::size_t j=i;j>0;){--j;if(x[j]>x[i])break;leftmin=std::min(leftmin,x[j]);}
        for(std::size_t j=end+1;j<x.size();++j){if(x[j]>x[i])break;rightmin=std::min(rightmin,x[j]);}
        if(x[i]-std::max(leftmin,rightmin)>=required)++count;
        i=end;
    }
    return count;
}
inline std::vector<double> moments(const std::vector<double>& x) {
    if(x.empty())return std::vector<double>(8,0);
    double med=quantile(x,.5);std::vector<double> dev;dev.reserve(x.size());
    for(double v:x)dev.push_back(std::abs(v-med));
    return {mean(x),std::sqrt(variance(x)),quantile(dev,.5),
            quantile(x,.05),quantile(x,.25),med,quantile(x,.75),quantile(x,.95)};
}
inline double interp(const std::vector<double>& v,double p) {
    if(v.size()==1)return v[0];
    auto lo=static_cast<std::size_t>(std::floor(p));
    auto hi=std::min(lo+1,v.size()-1);
    return v[lo]+(v[hi]-v[lo])*(p-lo);
}
inline std::array<float,110> build_features(const std::vector<Sample>& received,
                                            const Calibration& cal) {
    if(received.empty())throw std::invalid_argument("empty receiver window");
    const unsigned ch=received.front().channel;
    if(ch>=9)throw std::invalid_argument("unknown channel");
    const std::size_t n=received.size();
    std::vector<double> v,t,z,dts,gaplog,deriv;
    v.reserve(n);t.reserve(n);z.reserve(n);
    for(std::size_t i=0;i<n;++i){
        const auto& r=received[i];
        if(r.channel!=ch || r.spacecraft!=received.front().spacecraft ||
           r.nominal_interval_s!=received.front().nominal_interval_s ||
           (i && r.acquisition_ns<=received[i-1].acquisition_ns))
            throw std::invalid_argument("mixed or unordered receiver window");
        v.push_back(r.value);
        t.push_back(static_cast<double>(r.acquisition_ns)/1e9);
        z.push_back(std::clamp((r.value-cal.median)/std::max(cal.scale,1e-9),-50.0,50.0));
    }
    const double denom=std::max(cal.cadence,1e-6);
    const auto jumps=diff(z),absdiff=[&]{std::vector<double>a;for(double k:jumps)a.push_back(std::abs(k));return a;}();
    for(std::size_t i=1;i<n;++i){
        const double dt=std::max(t[i]-t[i-1],0.0);dts.push_back(dt);
        gaplog.push_back(std::log1p(std::clamp(dt/denom,0.0,1e6)));
        deriv.push_back(jumps[i-1]/std::max(dt,denom*.05)*denom);
    }
    std::vector<double> feat;feat.reserve(110);
    auto add=[&](double a){feat.push_back(std::isfinite(a)?a:0);};
    auto addvec=[&](const std::vector<double>& a){for(double k:a)add(k);};
    // The first 18 positions match the saved benchmark feature order.
    const double mv=mean(v),varv=variance(v),stdv=std::sqrt(varv);
    double m3=0,m4=0;
    if(stdv>0){for(double a:v){double b=(a-mv)/stdv;m3+=b*b*b;m4+=b*b*b*b;}m3/=n;m4=m4/n-3;}
    double duration=static_cast<double>(((received.back().acquisition_ns-received.front().acquisition_ns)/1'000'000'000LL)%86400);
    double gaps_squared=0;
    for(std::size_t i=1;i<n;++i){
        std::int64_t whole=((received[i].acquisition_ns-received[i-1].acquisition_ns)/1'000'000'000LL)%86400;
        gaps_squared+=double(whole)*double(whole);
    }
    const auto d1=diff(v),d2=diff(d1);
    add(mv);add(varv);add(stdv);add(m3);add(m4);add(n);add(duration);
    add(n*received.front().nominal_interval_s);add(gaps_squared);
    add(duration>0?varv/duration:0);add(varv/n);
    add(peak_count(v));add(peak_count(smooth_same(v,10)));
    add(peak_count(smooth_same(v,20)));add(peak_count(d1));add(peak_count(d2));
    add(variance(d1));add(variance(d2));
    // The next 83 positions match waveform_and_features(..., window=128).
    std::vector<double> absz;for(double a:z)absz.push_back(std::abs(a));
    addvec(moments(z));addvec(moments(absz));addvec(moments(jumps));
    addvec(moments(absdiff));addvec(moments(deriv));addvec(moments(gaplog));
    add(ptp(z));add(n);add(t.back()-t.front());
    auto fraction=[&](const std::vector<double>& a,auto pred){
        if(a.empty())return 0.0;
        std::size_t k=0;
        for(double q:a)k+=pred(q);
        return double(k)/a.size();
    };
    add(fraction(z,[](double a){return std::abs(a)>1e-3;}));
    add(fraction(v,[](double a){return std::abs(a)<1e-10;}));
    for(double threshold:{1.0,2.0,4.0})add(fraction(absdiff,[&](double a){return a>threshold;}));
    for(double multiplier:{2.0,5.0,10.0})add(fraction(dts,[&](double a){return a>multiplier*denom;}));
    if(n>1){
        double zm=mean(z),numerator=0,denominator=1e-8;
        for(double a:z)denominator+=(a-zm)*(a-zm);
        for(std::size_t i=1;i<n;++i)numerator+=(z[i-1]-zm)*(z[i]-zm);
        add(numerator/denominator);
        double med=quantile(z,.5);std::size_t flips=0;
        for(std::size_t i=1;i<n;++i)flips+=(std::signbit(z[i]-med)!=std::signbit(z[i-1]-med));
        add(double(flips)/(n-1));
    }else{add(0);add(0);}
    for(std::size_t radius:{4,8,16,32}){
        if(n>=radius){
            std::vector<double> a(z.end()-radius,z.end()),b(z.begin(),z.begin()+radius);
            add(mean(a));add(std::sqrt(variance(a)));add(mean(b));add(std::sqrt(variance(b)));
        }else for(int k=0;k<4;++k)add(0);
    }
    std::array<double,128> interpz{};
    for(std::size_t i=0;i<128;++i)
        interpz[i]=interp(z,double(i)*(n-1)/127);
    const double im=std::accumulate(interpz.begin(),interpz.end(),0.0)/128;
    std::array<double,65> power{};double total=0;
    for(unsigned k=0;k<=64;++k){
        std::complex<double> sum{0,0};
        for(unsigned j=0;j<128;++j){
            double a=-2*3.14159265358979323846*k*j/128;
            sum+=(interpz[j]-im)*std::complex<double>(std::cos(a),std::sin(a));
        }
        power[k]=std::norm(sum);total+=power[k];
    }
    total=std::max(total,1e-9);
    for(auto [start,end]:{std::pair<unsigned,unsigned>{1,4},{4,12},{12,32},{32,65}}){
        double sum=0;for(unsigned k=start;k<end;++k)sum+=power[k];add(sum/total);
    }
    add(ptp(z)/(std::sqrt(variance(z))+.1));
    auto zd2=diff(jumps);add(fraction(zd2,[](double a){return std::abs(a)>2;}));
    for(unsigned i=0;i<9;++i)add(i==ch?1:0);
    if(feat.size()!=110)throw std::runtime_error("feature schema width mismatch");
    std::array<float,110> out{};
    for(unsigned i=0;i<110;++i)out[i]=static_cast<float>(std::clamp(feat[i],-1e9,1e9));
    return out;
}
}
