/*
 * Copyright (c) 2026:  Toni
 *
 * This file is part of UG4.
 *
 * UG4 is free software: you can redistribute it and/or modify it under the
 * terms of the GNU Lesser General Public License version 3 (as published by
 * the Free Software Foundation), with the additional attribution
 * requirements according to LGPL/GPL v3 §7:
 *
 * (1) The following notice must be displayed in the Appropriate Legal Notices
 * of covered and combined works: "Based on UG4 (www.ug4.org/license)".
 *
 * (2) The following notice must be displayed at a prominent place in the
 * terminal output of covered works: "Based on UG4 (www.ug4.org/license)".
 *
 * (3) The following bibliography is recommended for citation and must be
 * preserved in all covered files:
 * "Reiter, S., Vogel, A., Heppner, I., Rupp, M., and Wittum, G. A massively
 *   parallel geometric multigrid solver on hierarchically distributed grids.
 *   Computing and visualization in science 16, 4 (2013), 151-164"
 * "Vogel, A., Reiter, A., Rupp, M., Nägel, A., and Wittum, G. UG4 -- a novel
 *   flexible software system for simulating pde based models. Computing and
 *   visualization in science 16, 4 (2013), 165-179"
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser
 * General Public License for more details.
 */

#ifndef __H__UG__LIB_ALGEBRA__OPERATOR__PRECONDITIONER__JACOBI_PARALLEL__
#define __H__UG__LIB_ALGEBRA__OPERATOR__PRECONDITIONER__JACOBI_PARALLEL__

#include "lib_algebra/operator/preconditioner/jacobi.h"

#ifdef UG_OPENMP
#include <omp.h>
#endif

namespace ug {

template <typename TAlgebra>
class Jacobi_Parallel : public Jacobi<TAlgebra>
{
	typedef Jacobi<TAlgebra> base_type;
	typedef typename TAlgebra::vector_type vector_type;
	typedef typename TAlgebra::matrix_type matrix_type;

public:
	Jacobi_Parallel() : base_type(), m_numThreads(1) {
		initialize_openmp();
	}

	explicit Jacobi_Parallel(number damp) : base_type(damp), m_numThreads(1) {
		initialize_openmp();
	}

	Jacobi_Parallel(const Jacobi_Parallel<TAlgebra> &parent)
		: base_type(parent), m_numThreads(parent.m_numThreads) {}


	virtual SmartPtr<ILinearIterator<vector_type> > clone() {
		return make_sp(new Jacobi_Parallel<TAlgebra>(*this));
	}

	void set_num_threads(int numThreads)
	{
#ifdef UG_OPENMP
		const int maxThreads = omp_get_max_threads();
		UG_COND_THROW(numThreads < 0,
			"Jacobi_Parallel: Thread count must be zero (runtime default) or positive.");
		m_numThreads = numThreads == 0 ? maxThreads : numThreads;
		SetOpenMPThreadCount(numThreads);
		UG_LOG("Jacobi_Parallel: Using " << m_numThreads << " OpenMP thread(s).\n");
#else
		UG_COND_THROW(numThreads < 0 || numThreads > 1,
			"Jacobi_Parallel: A thread count greater than one requires an OpenMP-enabled UG4 build.");
		m_numThreads = numThreads == 0 ? 1 : numThreads;
		SetOpenMPThreadCount(numThreads);
		UG_LOG("Jacobi_Parallel: OpenMP is disabled; using one thread.\n");
#endif
	}

protected:
	virtual const char* name() const
	{
		return "Jacobi_Parallel";
	}

	virtual bool step(SmartPtr<MatrixOperator<matrix_type, vector_type> >,
	                  vector_type& c, const vector_type& d)
	{
		PROFILE_BEGIN_GROUP(Jacobi_Parallel_step, "algebra Jacobi Parallel");

		const size_t numRows = this->m_diagInv.size();


		const double loopStart = this->m_measureLoopTime ? get_clock_s() : 0.0;



#ifdef UG_OPENMP
		const int numThreads = m_numThreads;
#pragma omp parallel for num_threads(numThreads)
#endif

		for(size_t i = 0; i < numRows; ++i)
			MatMult(c[i], 1.0, this->m_diagInv[i], d[i]);
		
		
			if(this->m_measureLoopTime)
			this->m_loopTime += get_clock_s() - loopStart;

#ifdef UG_PARALLEL
		c.set_storage_type(PST_ADDITIVE);
		if(!c.change_storage_type(PST_CONSISTENT))
		{
			UG_LOG("ERROR in 'Jacobi_Parallel::apply': "
			       "Cannot change parallel status of correction to consistent.\n");
			return false;
		}
#endif
		return true;
	}

private:
	void initialize_openmp()
	{
#ifdef UG_OPENMP
		const int maxThreads = omp_get_max_threads();
		m_numThreads = maxThreads;
		UG_LOG("Jacobi_Parallel: OpenMP initialized; maximum available threads: "
		       << maxThreads << ".\n");
#else
		m_numThreads = 1;
		UG_LOG("Jacobi_Parallel: OpenMP is disabled; using one thread.\n");
#endif
	}

	int m_numThreads;
};

} // namespace ug

#endif // __H__UG__LIB_ALGEBRA__OPERATOR__PRECONDITIONER__JACOBI_PARALLEL__
