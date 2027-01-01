#include "pricer/ImpliedVolatility.hpp"
#include <gtest/gtest.h>
#include <iostream>
#include <iomanip>
#include <vector>

TEST(ImpliedVolTest, ImpliedVolatilitySolver) {
	const double spot = 100.;
	const double strike = 100.;
	const double r = 0.04;
    const double q = 0.015;
	const double vol = 0.24;
	const double T = 1.0;
	const double target = pricer::analyticalBlackScholesCall(spot, strike, r, q, vol, T);
	std::optional<double> iv = pricer::impliedVolCall(target, spot, strike, r, q, T);
	
    ASSERT_TRUE(iv.has_value()) << "Solver returned std::nullopt for a valid ATM call price";
	
	std::cout<< std::fixed << std::setprecision(6) 
		<<" Target: "<< target<< " Implied volatility: "<< *iv << std::endl;
	
	EXPECT_NEAR(*iv, vol, 1e-10)
        << "Implied vol mismatch: got " << *iv << " instead of expected " << vol;
		
}