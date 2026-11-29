#include <act.hpp>
#include <cmath>
#include <iostream>
#include <parameter.hpp>
#include <vector>
extern Parameter par;

using namespace ACT;
namespace
{
    /**
     * @brief Computes the geometric mean of the ACT values of all pixel with
     * the same spin as the spin of the position argument.
     * @param act_field
     * @param sigma the CPM grid used
     * @param pos The position on which the mean is computed
     * @warning Ensure that pos is a valid position in the bounds of sigma.
     * @return The geometric mean.
     */
    double GeoMetricMean(ActField const &act_field, int **sigma, PixelPos pos)
    {
        // NO BOUNDS CHECK for sigma
        int mainspin = sigma[pos.x][pos.y];
        double output = 1.0;
        int count = 0;
        for (int i = -1; i <= 1; i++)
            for (int j = -1; j <= 1; j++)
            {
                PixelPos neighbour_pos(i, j);
                neighbour_pos += pos;

		// Checking periodic boundaries for neighbour_pos 
		if (par.periodic_boundaries)
		{
		int sizex = par.sizex;
		int sizey = par.sizey;
		     if (neighbour_pos.x <= 0)
        	          neighbour_pos.x += sizex - 2;
      		     if (neighbour_pos.y <= 0)
        		  neighbour_pos.y += sizey - 2;
      		     if (neighbour_pos.x >= sizex - 1)
        		  neighbour_pos.x += - sizex + 2;
      		     if (neighbour_pos.y >= sizey - 1)
        		  neighbour_pos.y += - sizey + 2;
		}

                if (sigma[neighbour_pos.x][neighbour_pos.y] == mainspin)
                {
                    double value = act_field.Value(neighbour_pos);
                    if (value <= 0.0)
                    {
                        return 0.0;
                    }
                    count++;
                    output *= value;
                }
            }
        if (count == 0.0)
            return 0.0;
        return std::pow(output, 1.0 / count);
    }
}

void ActField::IncreaseValue(PixelPos pos, double value)
{
    value_[pos] += value;
}

double ActField::Value(PixelPos pos) const
{
    auto it = value_.find(pos);
    if (it != value_.end()) // If found, note: value_.end() points to the
                            // element past the last element.
    {
        return it->second;
    }
    return 0.0;
}

void ActField::SetValue(PixelPos pos, double value)
{
    if (value > 0.0)
        value_[pos] = value;
    else
    {
        value_.erase(pos);
    }
}

void ActField::Decrease()
{
    auto it = value_.begin();
    while (it != value_.end())
    {
        it->second -= 1.0;
        if (it->second <= 0.0)
        {
            it = value_.erase(it);
        }
        else
        {
            it++;
        }
    }
}

double ACT::DeltaH(ActField const &act_field, int **sigma, PixelPos from,
                   PixelPos to, double const lambda_act, double const max_Act)
{
    double GM_source = GeoMetricMean(act_field, sigma, from);

    // If medium has positive act, something went wrong somewhere. It is catched here.
    if (sigma[from.x][from.y] == 0 && GM_source > 0)
        throw std::runtime_error("from medium has positive act!!");

    double GM_target = GeoMetricMean(act_field, sigma, to);
    if (sigma[to.x][to.y] == 0 && GM_target > 0)
        throw std::runtime_error("to medium has positive act!!");

    return (lambda_act / max_Act) * (GM_source - GM_target);
}

double ACT::DeltaH(ActField const &act_field, int **sigma, int tau_source, int tau_target, PixelPos from,
                   PixelPos to, std::vector<double> lambda_acts, std::vector<double> max_Acts)
{
    double GM_source = GeoMetricMean(act_field, sigma, from);
    double lambda_act;
    double max_Act;

    // If medium has positive act, something went wrong somewhere. It is catched here.
    if (sigma[from.x][from.y] == 0 && GM_source > 0)
        throw std::runtime_error("from medium has positive act!!");

    double GM_target = GeoMetricMean(act_field, sigma, to);
    if (sigma[to.x][to.y] == 0 && GM_target > 0)
        throw std::runtime_error("to medium has positive act!!");

	// use parameters for the source cell, unless that is the background.
	// In that case, use parameters of the target cell.
    if (sigma[from.x][from.y] !=0){
        lambda_act = lambda_acts[tau_source];
        max_Act = max_Acts[tau_source];
    } else {
        lambda_act = lambda_acts[tau_target];
        max_Act = max_Acts[tau_target];
    }

    return (lambda_act / max_Act) * (GM_source - GM_target);
}

void ACT::commit_move(ActField &act_field, int **sigma, PixelPos from,
                      PixelPos to)
{
    if (sigma[from.x][from.y] > 0)
    {
        act_field.SetValue(to, par.max_Act);
    }

    if (sigma[from.x][from.y] == 0)
        act_field.SetValue(to, 0);
}
void ACT::commit_move(ActField &act_field, int **sigma, int tau_source, int tau_target,
                        std::vector<double> max_Acts, PixelPos from, PixelPos to)
{
    int max_Act;

    if (sigma[from.x][from.y] !=0){
        max_Act = max_Acts[tau_source];
    } else {
        max_Act = max_Acts[tau_target];
    }

    if (sigma[from.x][from.y] > 0)
    {
        act_field.SetValue(to, max_Act);
    }

    if (sigma[from.x][from.y] == 0)
        act_field.SetValue(to, 0);
}