/*
 * Standalone Jacobi preconditioner with OpenMP and MPI support.
 */

#ifndef __H__UG__LIB_ALGEBRA__OPERATOR__PRECONDITIONER__JACOBI_PARALLEL_NEU__
#define __H__UG__LIB_ALGEBRA__OPERATOR__PRECONDITIONER__JACOBI_PARALLEL_NEU__

#include "lib_algebra/operator/interface/preconditioner.h"
#include "lib_algebra/small_algebra/additional_math.h"
#include "lib_algebra/cpu_algebra/vector.h"
#include "lib_algebra/cpu_algebra/openmp_thread_config.h"
#include "common/stopwatch.h"
#include <chrono>

#ifdef UG_OPENMP
#include <omp.h>
#endif

namespace ug {

template <typename TAlgebra>
class Jacobi_Parallel_Neu : public IPreconditioner<TAlgebra>
{
public:
	typedef TAlgebra algebra_type;
	typedef typename TAlgebra::vector_type vector_type;
	typedef typename TAlgebra::matrix_type matrix_type;
	typedef MatrixOperator<matrix_type, vector_type> matrix_operator_type;
	typedef IPreconditioner<TAlgebra> base_type;

	Jacobi_Parallel_Neu()
		: base_type(), m_measureLoopTime(false), m_loopTime(0.0),
		  m_bBlock(true), m_numThreads(1)
	{
		this->set_damp(1.0);
		initialize_openmp();
	}

	explicit Jacobi_Parallel_Neu(number damp)
		: base_type(), m_measureLoopTime(false), m_loopTime(0.0),
		  m_bBlock(true), m_numThreads(1)
	{
		this->set_damp(damp);
		initialize_openmp();
	}

	Jacobi_Parallel_Neu(const Jacobi_Parallel_Neu<TAlgebra>& parent)
		: base_type(parent), m_diagInv(parent.m_diagInv),
		  m_measureLoopTime(parent.m_measureLoopTime), m_loopTime(0.0),
		  m_bBlock(parent.m_bBlock), m_numThreads(parent.m_numThreads)
	{}

	virtual ~Jacobi_Parallel_Neu() {}

	virtual SmartPtr<ILinearIterator<vector_type> > clone()
	{
		return make_sp(new Jacobi_Parallel_Neu<TAlgebra>(*this));
	}

	virtual bool supports_parallel() const
	{
		return true;
	}

	virtual std::string config_string() const
	{
		std::stringstream ss;
		ss << name() << "( damping = " << this->m_spDamping->config_string() << ")";
		return ss.str();
	}

	void set_block(bool b)
	{
		m_bBlock = b;
	}

	void enable_loop_timing(bool enable)
	{
		m_measureLoopTime = enable;
	}

	void reset_loop_time()
	{
		m_loopTime = 0.0;
	}

	double get_loop_time() const
	{
		return m_loopTime;
	}

	void set_num_threads(int numThreads)
	{


#ifdef UG_OPENMP
		const int maxThreads = omp_get_max_threads();
		UG_COND_THROW(numThreads < 0,
			"Jacobi_Parallel_Neu: Thread count must be zero (runtime default) or positive.");
		m_numThreads = numThreads == 0 ? maxThreads : numThreads;
		SetOpenMPThreadCount(numThreads);
		UG_LOG("Jacobi_Parallel_Neu: Using " << m_numThreads << " OpenMP threads.\n");
#else

		UG_COND_THROW(numThreads < 0 || numThreads > 1,
			"Jacobi_Parallel_Neu: A thread count greater than one requires an OpenMP enabled.");
		m_numThreads = numThreads == 0 ? 1 : numThreads;
		SetOpenMPThreadCount(numThreads);
		UG_LOG("Jacobi_Parallel_Neu: OpenMP is disabled; using one thread.\n");
#endif
	}

	virtual bool init(SmartPtr<ILinearOperator<vector_type> > J,
	                  const vector_type& u)
	{
		SmartPtr<matrix_operator_type> pOp =
			J.template cast_dynamic<matrix_operator_type>();

		if(pOp.invalid())
			UG_THROW(name() << "::init': Passed Operator is not based on matrix. "
			        "This Preconditioner can only handle matrix-based operators.");

		return init(pOp);
	}

	virtual bool init(SmartPtr<ILinearOperator<vector_type> > L)
	{
		this->m_spDefectOperator = L;
		if(this->m_bOtherApproxOperator)
			return true;

		SmartPtr<matrix_operator_type> pOp =
			L.template cast_dynamic<matrix_operator_type>();

		if(pOp.invalid())
			UG_THROW(name() << "::init': Passed Operator is not based on matrix. "
			        "This Preconditioner can only handle matrix-based operators.");

		return init(pOp);
	}

	bool init(SmartPtr<matrix_operator_type> op)
	{
		this->m_spApproxOperator = op;
		this->m_spDefectOperator = op;

		if(this->m_spApproxOperator.invalid())
			UG_THROW(name() << "::init': Passed Operator is invalid.");

		if(!preprocess(this->m_spApproxOperator))
		{
			UG_LOG("ERROR in '" << name() << "::init': Preprocess failed.\n");
			return false;
		}

		this->m_bInit = true;
		return true;
	}

	virtual bool apply(vector_type& c, const vector_type& d)
	{
		PROFILE_BEGIN_GROUP(Jacobi_Parallel_Neu_apply,
		                    "algebra Jacobi Parallel Neu");

		if(!this->m_bInit)
		{
			UG_LOG("ERROR in '" << name() << "::apply': Iterator not initialized.\n");
			return false;
		}

#ifdef UG_PARALLEL
		if(!d.has_storage_type(PST_ADDITIVE))
			UG_THROW(name() << "::apply: Wrong parallel storage format. "
			        "Defect must be additive.");
#endif

		THROW_IF_NOT_EQUAL_4(c.size(), d.size(),
			this->m_spApproxOperator->num_rows(),
			this->m_spApproxOperator->num_cols());

		if(!step(this->m_spApproxOperator, c, d))
		{
			UG_LOG("ERROR in '" << name() << "::apply': Step Routine failed.\n");
			return false;
		}

		if(!this->damping()->constant_damping())
		{
			const number kappa = this->damping()->damping(
				c, d, this->m_spApproxOperator);
			if(kappa != 1.0)
				c *= kappa;
		}

#ifdef UG_PARALLEL
		if(!c.change_storage_type(PST_CONSISTENT))
			UG_THROW(name() << "::apply': Cannot change parallel storage "
			        "type of correction to consistent.");
#endif

		return true;
	}

	virtual bool apply_update_defect(vector_type& c, vector_type& d)
	{
		if(!apply(c, d))
			return false;

		this->m_spDefectOperator->apply_sub(d, c);
		return true;
	}

	virtual void set_approximation(SmartPtr<matrix_operator_type> approx)
	{
		UG_COND_THROW(!approx.valid(), "");
		this->m_spApproxOperator = approx;
		if(!preprocess(this->m_spApproxOperator))
			UG_THROW("ERROR in '" << name() << "::init': Preprocess failed.\n");
		this->m_bOtherApproxOperator = true;
	}

	SmartPtr<ILinearOperator<vector_type> > defect_operator()
	{
		return this->m_spDefectOperator;
	}

	SmartPtr<matrix_operator_type> approx_operator()
	{
		return this->m_spApproxOperator;
	}

protected:
	virtual const char* name() const
	{
		return "Jacobi_Parallel_Neu";
	}

	virtual bool preprocess(SmartPtr<matrix_operator_type> pOp)
	{
		PROFILE_BEGIN_GROUP(Jacobi_Parallel_Neu_preprocess,
		                    "algebra Jacobi Parallel Neu");

		matrix_type& mat = *pOp;
		const size_t size = mat.num_rows();
		if(size != mat.num_cols())
		{
			UG_LOG("Square Matrix needed for Jacobi Iteration.\n");
			return false;
		}

		m_diagInv.resize(size);

#ifdef UG_PARALLEL
		ParallelVector<Vector<typename matrix_type::value_type> > diag;
		diag.resize(size);
		diag.set_layouts(mat.layouts());

		for(size_t i = 0; i < diag.size(); ++i)
			diag[i] = mat(i, i);

		diag.set_storage_type(PST_ADDITIVE);
		diag.change_storage_type(PST_CONSISTENT);

		if(diag.size() > 0 && !CheckVectorInvertible(diag))
			return false;
#endif

		number damp = 1.0;
		if(this->damping()->constant_damping())
			damp = this->damping()->damping();

		typename matrix_type::value_type m;
		for(size_t i = 0; i < mat.num_rows(); ++i)
		{
#ifdef UG_PARALLEL
			typename matrix_type::value_type& d = diag[i];
#else
			typename matrix_type::value_type& d = mat(i, i);
#endif
			if(!m_bBlock)
				GetDiag(m, d);
			else
				m = d;

			m *= 1.0 / damp;
			GetInverse(m_diagInv[i], m);
		}

		return true;
	}

	virtual bool step(SmartPtr<matrix_operator_type>,
	                  vector_type& c, const vector_type& d)
	{
		PROFILE_BEGIN_GROUP(Jacobi_Parallel_Neu_step,
		                    "algebra Jacobi Parallel Neu");

		const size_t numRows = m_diagInv.size();

		typedef std::chrono::steady_clock clock_type;
		clock_type::time_point loopStart;

		if(m_measureLoopTime)
			loopStart = clock_type::now();

		#ifdef UG_OPENMP
			const int numThreads = m_numThreads;
		#pragma omp parallel for num_threads(numThreads) schedule(static) if(numThreads > 1)
		#endif

		for(size_t i = 0; i < numRows; ++i) {
			c[i] = m_diagInv[i] * d[i];
		}

		if(m_measureLoopTime) {
			m_loopTime += std::chrono::duration<double>(
				clock_type::now() - loopStart).count();
		}

#ifdef UG_PARALLEL
		c.set_storage_type(PST_ADDITIVE);
		if(!c.change_storage_type(PST_CONSISTENT))
		{
			UG_LOG("ERROR in 'Jacobi_Parallel_Neu::apply': "
			       "Cannot change parallel status of correction to consistent.\n");
			return false;
		}
#endif

		return true;
	}

	virtual bool postprocess()
	{
		return true;
	}

private:
	void initialize_openmp()
	{
#ifdef UG_OPENMP
		const int maxThreads = omp_get_max_threads();
		m_numThreads = maxThreads;
		UG_LOG("Jacobi_Parallel_Neu: OpenMP initialized; maximum available threads: "
		       << maxThreads << ".\n");
#else
		m_numThreads = 1;
		UG_LOG("Jacobi_Parallel_Neu: OpenMP is disabled; using one thread.\n");
#endif
	}

	typedef typename block_traits<typename matrix_type::value_type>::inverse_type inverse_type;
	std::vector<inverse_type> m_diagInv;
	bool m_bBlock;
	bool m_measureLoopTime;
	double m_loopTime;
	int m_numThreads;
};

} // namespace ug

#endif // __H__UG__LIB_ALGEBRA__OPERATOR__PRECONDITIONER__JACOBI_PARALLEL_NEU__
